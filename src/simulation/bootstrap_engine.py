"""
Bootstrap Engine for Statistical Validation

This module provides the core bootstrap functionality with automatic method selection
based on autocorrelation analysis and SciPy integration where possible.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Callable, Optional, Union
import warnings

try:
    from scipy import stats as scipy_stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    warnings.warn("SciPy not available, using custom implementations")

from .autocorr_detection import AutocorrelationDetector
from .confidence_intervals import ConfidenceIntervals
from .statistical_tests import StatisticalTests


@dataclass
class BootstrapResult:
    """
    Results from bootstrap statistical test.
    
    Attributes:
        statistic: Original test statistic (e.g., t-statistic)
        p_value: P-value from bootstrap test
        confidence_interval: Confidence interval for the statistic
        effect_size: Cohen's d effect size
        statistical_power: Estimated statistical power
        bootstrap_distribution: Array of bootstrap statistics
        autocorrelation: Detected autocorrelation in data
        method_used: Bootstrap method used ('simple', 'block', or 'stationary')
        sample_size_recommendation: Recommended sample size for desired power
    """
    statistic: float
    p_value: float
    confidence_interval: Tuple[float, float]
    effect_size: float
    statistical_power: float
    bootstrap_distribution: np.ndarray
    autocorrelation: float
    method_used: str
    sample_size_recommendation: int = 0


class BootstrapEngine:
    """
    Core bootstrap engine with automatic method selection and SciPy integration.
    
    Features:
    - Automatic bootstrap method selection based on autocorrelation
    - SciPy integration for standard methods where available
    - Block bootstrap for time-series data
    - Comprehensive statistical analysis including power and effect sizes
    """
    
    def __init__(self, 
                 use_scipy: bool = True, 
                 autocorr_threshold: float = 0.1,
                 confidence_level: float = 0.95,
                 random_state: Optional[int] = None):
        """
        Initialize the bootstrap engine.
        
        Args:
            use_scipy: Whether to use SciPy functions when available
            autocorr_threshold: Threshold for switching to block bootstrap
            confidence_level: Default confidence level for intervals
            random_state: Random seed for reproducibility
        """
        self.use_scipy = use_scipy and SCIPY_AVAILABLE
        self.autocorr_threshold = autocorr_threshold
        self.confidence_level = confidence_level
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
        
        # Initialize components
        self.autocorr_detector = AutocorrelationDetector()
        self.confidence_intervals = ConfidenceIntervals()
        self.statistical_tests = StatisticalTests()
    
    def detect_autocorrelation(self, data: np.ndarray) -> float:
        """
        Detect first-order autocorrelation to choose resampling method.
        
        Args:
            data: 1D array of time series data
            
        Returns:
            First-order autocorrelation coefficient
        """
        return self.autocorr_detector.detect_autocorrelation(data)
    
    def resample(self, 
                 data: np.ndarray, 
                 n_bootstrap: int, 
                 method: str = 'auto') -> np.ndarray:
        """
        Auto-select between simple and block bootstrap based on autocorrelation.
        
        Args:
            data: 1D array of data to resample
            n_bootstrap: Number of bootstrap samples
            method: Bootstrap method ('auto', 'simple', 'block', 'stationary')
            
        Returns:
            2D array where each row is a bootstrap sample
        """
        if method == 'auto':
            autocorr = abs(self.detect_autocorrelation(data))
            if autocorr < self.autocorr_threshold:
                method = 'simple'
            elif autocorr < 0.3:
                method = 'block'
            else:
                method = 'stationary'
        
        n = len(data)
        bootstrap_samples = np.zeros((n_bootstrap, n))
        
        if method == 'simple':
            # Simple bootstrap: random sampling with replacement
            for i in range(n_bootstrap):
                indices = np.random.choice(n, size=n, replace=True)
                bootstrap_samples[i] = data[indices]
        
        elif method == 'block':
            # Block bootstrap with optimal block size
            block_size = self._optimal_block_size(data)
            bootstrap_samples = self._block_bootstrap(data, n_bootstrap, block_size)
        
        elif method == 'stationary':
            # Stationary bootstrap with random block lengths
            avg_block_length = max(3, int(0.1 * n))  # 10% of data length
            bootstrap_samples = self._stationary_bootstrap(data, n_bootstrap, avg_block_length)
        
        else:
            raise ValueError(f"Unknown method: {method}. Use 'auto', 'simple', 'block', or 'stationary'")
        
        return bootstrap_samples
    
    def bootstrap_ttest(self, 
                        returns: np.ndarray, 
                        null_mean: float = 0.0,
                        n_bootstrap: int = 5000,
                        method: str = 'auto',
                        ci_method: str = 'percentile',
                        desired_power: float = 0.8) -> BootstrapResult:
        """
        Bootstrap t-test with SciPy integration where possible.
        
        Args:
            returns: 1D array of strategy returns
            null_mean: Null hypothesis mean
            n_bootstrap: Number of bootstrap samples
            method: Bootstrap method ('auto', 'simple', 'block', 'stationary')
            ci_method: Confidence interval method ('percentile', 'bc', 'bca')
            desired_power: Desired statistical power for sample size recommendation
            
        Returns:
            BootstrapResult with comprehensive test results
        """
        if len(returns) == 0:
            raise ValueError("Returns array cannot be empty")
        
        # Original statistics
        original_t_stat, original_p_value = self.statistical_tests.one_sample_ttest(returns, null_mean)
        effect_size = self.statistical_tests.cohens_d(returns, null_mean)
        power = self.statistical_tests.estimate_power(effect_size, len(returns))
        sample_size_rec = self.statistical_tests.recommend_sample_size(effect_size, desired_power)
        
        # Detect autocorrelation for method selection
        autocorr = self.detect_autocorrelation(returns)
        
        # Determine actual method used
        if method == 'auto':
            actual_method = self.autocorr_detector.recommend_method(returns, self.autocorr_threshold)
        else:
            actual_method = method
        
        # Generate bootstrap distribution under null hypothesis
        # Center data around null mean for null distribution
        centered_data = returns - np.mean(returns) + null_mean
        bootstrap_samples = self.resample(centered_data, n_bootstrap, actual_method)
        
        # Calculate bootstrap t-statistics
        bootstrap_t_stats = np.zeros(n_bootstrap)
        for i in range(n_bootstrap):
            try:
                t_stat, _ = self.statistical_tests.one_sample_ttest(bootstrap_samples[i], null_mean)
                bootstrap_t_stats[i] = t_stat
            except (ValueError, ZeroDivisionError):
                bootstrap_t_stats[i] = 0.0  # Handle edge cases
        
        # Bootstrap p-value
        bootstrap_p_value = self.statistical_tests.bootstrap_p_value(
            original_t_stat, bootstrap_t_stats, 'two-tailed'
        )
        
        # Confidence interval for the mean
        mean_statistic = lambda x: np.mean(x)
        
        if ci_method == 'bca':
            ci_lower, ci_upper = self.confidence_intervals.bca_interval(
                returns, mean_statistic, np.array([np.mean(bootstrap_samples[i]) for i in range(n_bootstrap)]),
                float(np.mean(returns)), self.confidence_level
            )
        elif ci_method == 'bc':
            mean_bootstrap_dist = np.array([np.mean(bootstrap_samples[i]) for i in range(n_bootstrap)])
            ci_lower, ci_upper = self.confidence_intervals.bias_corrected_interval(
                mean_bootstrap_dist, float(np.mean(returns)), self.confidence_level
            )
        else:  # percentile
            mean_bootstrap_dist = np.array([np.mean(bootstrap_samples[i]) for i in range(n_bootstrap)])
            ci_lower, ci_upper = self.confidence_intervals.percentile_interval(
                mean_bootstrap_dist, self.confidence_level
            )
        
        return BootstrapResult(
            statistic=original_t_stat,
            p_value=bootstrap_p_value,
            confidence_interval=(ci_lower, ci_upper),
            effect_size=effect_size,
            statistical_power=power,
            bootstrap_distribution=bootstrap_t_stats,
            autocorrelation=autocorr,
            method_used=actual_method,
            sample_size_recommendation=sample_size_rec
        )
    
    def confidence_interval(self, 
                           statistic_func: Callable[[np.ndarray], float],
                           data: np.ndarray,
                           n_bootstrap: int = 5000,
                           method: str = 'bca',
                           bootstrap_method: str = 'auto') -> Tuple[float, float]:
        """
        BCa confidence intervals using SciPy or custom implementation.
        
        Args:
            statistic_func: Function that computes the statistic
            data: Original data array
            n_bootstrap: Number of bootstrap samples
            method: CI method ('percentile', 'bc', 'bca')
            bootstrap_method: Bootstrap resampling method
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        # Original statistic
        original_stat = statistic_func(data)
        
        # Generate bootstrap distribution
        bootstrap_samples = self.resample(data, n_bootstrap, bootstrap_method)
        bootstrap_stats = np.array([statistic_func(sample) for sample in bootstrap_samples])
        
        # Compute confidence interval
        return self.confidence_intervals.compute_interval(
            bootstrap_stats, method, self.confidence_level,
            data, statistic_func, original_stat
        )
    
    def _optimal_block_size(self, data: np.ndarray) -> int:
        """
        Determine optimal block size using O(n^{1/3}) rule.
        
        Args:
            data: Time series data
            
        Returns:
            Optimal block size
        """
        n = len(data)
        # Theoretical guidance: b ∼ O(n^{1/3}) with empirical constant c ≈ 2.0
        c = 2.0
        block_size = max(1, int(c * (n ** (1/3))))
        return min(block_size, n // 2)  # Don't exceed half the data length
    
    def _block_bootstrap(self, data: np.ndarray, n_bootstrap: int, block_size: int) -> np.ndarray:
        """
        Generate block bootstrap samples.
        
        Args:
            data: Original data
            n_bootstrap: Number of bootstrap samples
            block_size: Size of each block
            
        Returns:
            Bootstrap samples
        """
        n = len(data)
        n_blocks_needed = int(np.ceil(n / block_size))
        bootstrap_samples = np.zeros((n_bootstrap, n))
        
        for i in range(n_bootstrap):
            sample = []
            for _ in range(n_blocks_needed):
                # Random starting point for block
                start_idx = np.random.randint(0, n - block_size + 1)
                block = data[start_idx:start_idx + block_size]
                sample.extend(block)
            
            # Trim to original length
            bootstrap_samples[i] = sample[:n]
        
        return bootstrap_samples
    
    def _stationary_bootstrap(self, data: np.ndarray, n_bootstrap: int, avg_block_length: float) -> np.ndarray:
        """
        Generate stationary bootstrap samples with random block lengths.
        
        Args:
            data: Original data
            n_bootstrap: Number of bootstrap samples
            avg_block_length: Average block length
            
        Returns:
            Bootstrap samples
        """
        n = len(data)
        p = 1.0 / avg_block_length  # Probability of ending a block
        bootstrap_samples = np.zeros((n_bootstrap, n))
        
        for i in range(n_bootstrap):
            sample = []
            while len(sample) < n:
                # Random starting point
                start_idx = np.random.randint(0, n)
                
                # Generate block with geometric length
                block_length = 1
                while np.random.random() > p and len(sample) + block_length < n:
                    block_length += 1
                
                # Extract block (wrap around if necessary)
                block = []
                for j in range(block_length):
                    idx = (start_idx + j) % n
                    block.append(data[idx])
                
                sample.extend(block)
            
            # Trim to original length
            bootstrap_samples[i] = sample[:n]
        
        return bootstrap_samples 