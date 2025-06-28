"""
Bootstrap Engine for Statistical Validation

This module provides the core bootstrap functionality with automatic method selection
based on autocorrelation analysis, SciPy integration, and CuPy GPU acceleration.
"""

import numpy as np
import cupy as cp
from dataclasses import dataclass
from typing import Tuple, Callable, Optional, Union

# Core dependencies - always required
import scipy.stats as stats
from scipy import sparse

from .autocorr_detection import AutocorrelationDetector
from .confidence_intervals import ConfidenceIntervals
from .statistical_tests import StatisticalTests

# Type alias for arrays that can be on CPU or GPU
ArrayLike = Union[np.ndarray, cp.ndarray]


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
        computation_device: Device used for computation ('cpu' or 'gpu')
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
    computation_device: str = 'cpu'


class BootstrapEngine:
    """
    Core bootstrap engine with automatic method selection, SciPy integration,
    and CuPy GPU acceleration.
    
    Features:
    - Automatic bootstrap method selection based on autocorrelation
    - SciPy integration for all statistical calculations
    - CuPy GPU acceleration for large-scale computations
    - Block bootstrap for time-series data
    - Comprehensive statistical analysis including power and effect sizes
    """
    
    def __init__(self, 
                 use_gpu: bool = True,
                 autocorr_threshold: float = 0.1,
                 confidence_level: float = 0.95,
                 random_state: Optional[int] = None):
        """
        Initialize the bootstrap engine.
        
        Args:
            use_gpu: Whether to use GPU acceleration
            autocorr_threshold: Threshold for switching to block bootstrap
            confidence_level: Default confidence level for intervals
            random_state: Random seed for reproducibility
        """
        # GPU setup
        self.use_gpu = use_gpu
        if self.use_gpu:
            self.xp = cp
            self.device = cp.cuda.Device()
        else:
            self.xp = np
            self.device = None
        
        self.autocorr_threshold = autocorr_threshold
        self.confidence_level = confidence_level
        self.random_state = random_state
        
        # Set random seeds
        if random_state is not None:
            np.random.seed(random_state)
            if self.use_gpu:
                cp.random.seed(random_state)
        
        # Initialize components
        self.autocorr_detector = AutocorrelationDetector()
        self.confidence_intervals = ConfidenceIntervals()
        self.statistical_tests = StatisticalTests()
    
    def _to_device(self, array: np.ndarray) -> ArrayLike:
        """Move array to appropriate device (GPU or CPU)."""
        if self.use_gpu and isinstance(array, np.ndarray):
            return cp.asarray(array)
        return array
    
    def _to_cpu(self, array: ArrayLike) -> np.ndarray:
        """Move array back to CPU for final results."""
        if self.use_gpu and hasattr(array, 'get'):
            return array.get()  # type: ignore
        return np.asarray(array)
    
    def detect_autocorrelation(self, data: np.ndarray) -> float:
        """
        Detect first-order autocorrelation to choose resampling method.
        
        Args:
            data: 1D array of time series data
            
        Returns:
            First-order autocorrelation coefficient
        """
        result = self.autocorr_detector.detect_autocorrelation(data)
        return result['first_order_acf']
    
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
            method = self.autocorr_detector.recommend_method(data, self.autocorr_threshold)
        
        n = len(data)
        
        # Move data to device for computation
        device_data = self._to_device(data)
        
        if method == 'simple':
            bootstrap_samples = self._simple_bootstrap(device_data, n_bootstrap)
        elif method == 'block':
            block_size = self.autocorr_detector.optimal_block_length(data)
            bootstrap_samples = self._block_bootstrap(device_data, n_bootstrap, block_size)
        elif method == 'stationary':
            avg_block_length = max(3, int(0.1 * n))
            bootstrap_samples = self._stationary_bootstrap(device_data, n_bootstrap, avg_block_length)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'auto', 'simple', 'block', or 'stationary'")
        
        # Return CPU array
        return self._to_cpu(bootstrap_samples)
    
    def bootstrap_ttest(self, 
                        returns: np.ndarray, 
                        null_mean: float = 0.0,
                        n_bootstrap: int = 5000,
                        method: str = 'auto',
                        ci_method: str = 'percentile',
                        desired_power: float = 0.8) -> BootstrapResult:
        """
        Bootstrap t-test with SciPy integration and GPU acceleration.
        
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
        
        # Original statistics using SciPy
        t_test_result = self.statistical_tests.one_sample_ttest(returns, null_mean)
        original_t_stat = t_test_result['t_statistic']
        original_p_value = t_test_result['p_value']
        
        effect_size = self.statistical_tests.cohens_d(returns, null_mean=null_mean)
        
        power_result = self.statistical_tests.estimate_power(effect_size, sample_size=len(returns))
        power = power_result['power']
        
        sample_size_result = self.statistical_tests.estimate_power(effect_size, power=desired_power)
        sample_size_rec = int(sample_size_result['required_sample_size'])
        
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
        
        # Calculate bootstrap t-statistics using GPU if available
        device_samples = self._to_device(bootstrap_samples)
        bootstrap_t_stats = self._compute_bootstrap_t_stats(device_samples, null_mean)
        bootstrap_t_stats = self._to_cpu(bootstrap_t_stats)
        
        # Bootstrap p-value using SciPy
        bootstrap_p_value = self._bootstrap_p_value(original_t_stat, bootstrap_t_stats, 'two-sided')
        
        # Confidence interval for the mean
        mean_bootstrap_dist = self._to_cpu(self.xp.mean(self._to_device(bootstrap_samples), axis=1))
        
        if ci_method == 'bca':
            def mean_statistic(x):
                return np.mean(x)
            
            ci_lower, ci_upper = self.confidence_intervals.bca_interval(
                mean_bootstrap_dist, float(np.mean(returns)), returns,
                statistic_func=mean_statistic, confidence_level=self.confidence_level
            )
        elif ci_method == 'bc':
            ci_lower, ci_upper = self.confidence_intervals.bias_corrected_interval(
                mean_bootstrap_dist, float(np.mean(returns)), self.confidence_level
            )
        else:  # percentile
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
            sample_size_recommendation=sample_size_rec,
            computation_device='gpu' if self.use_gpu else 'cpu'
        )
    
    def confidence_interval(self, 
                           statistic_func: Callable[[np.ndarray], float],
                           data: np.ndarray,
                           n_bootstrap: int = 5000,
                           method: str = 'bca',
                           bootstrap_method: str = 'auto') -> Tuple[float, float]:
        """
        Confidence intervals using SciPy and GPU acceleration.
        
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
        
        # Compute statistics for each bootstrap sample
        bootstrap_stats = np.array([statistic_func(sample) for sample in bootstrap_samples])
        
        # Compute confidence interval using appropriate method
        if method == 'bca':
            return self.confidence_intervals.bca_interval(
                bootstrap_stats, original_stat, data, statistic_func, self.confidence_level
            )
        elif method == 'bc':
            return self.confidence_intervals.bias_corrected_interval(
                bootstrap_stats, original_stat, self.confidence_level
            )
        else:  # percentile
            return self.confidence_intervals.percentile_interval(
                bootstrap_stats, self.confidence_level
            )
    
    def _simple_bootstrap(self, 
                         data: ArrayLike, 
                         n_bootstrap: int) -> ArrayLike:
        """Generate simple bootstrap samples using GPU if available."""
        n = len(data)
        
        if self.use_gpu:
            # GPU implementation
            indices = cp.random.choice(n, size=(n_bootstrap, n), replace=True)
            return data[indices]
        else:
            # CPU implementation
            bootstrap_samples = np.zeros((n_bootstrap, n))
            for i in range(n_bootstrap):
                indices = np.random.choice(n, size=n, replace=True)
                bootstrap_samples[i] = data[indices]
            return bootstrap_samples
    
    def _block_bootstrap(self, 
                        data: ArrayLike, 
                        n_bootstrap: int, 
                        block_size: int) -> ArrayLike:
        """Generate block bootstrap samples."""
        n = len(data)
        n_blocks_needed = int(self.xp.ceil(n / block_size))
        
        if self.use_gpu:
            bootstrap_samples = cp.zeros((n_bootstrap, n))
            for i in range(n_bootstrap):
                sample = []
                for _ in range(n_blocks_needed):
                    start_idx = cp.random.randint(0, n - block_size + 1)
                    block = data[start_idx:start_idx + block_size]
                    sample.extend(block.get().tolist())  # type: ignore
                bootstrap_samples[i] = cp.array(sample[:n])
        else:
            bootstrap_samples = np.zeros((n_bootstrap, n))
            for i in range(n_bootstrap):
                sample = []
                for _ in range(n_blocks_needed):
                    start_idx = np.random.randint(0, n - block_size + 1)
                    block = data[start_idx:start_idx + block_size]
                    sample.extend(block)
                bootstrap_samples[i] = sample[:n]
        
        return bootstrap_samples
    
    def _stationary_bootstrap(self, 
                             data: ArrayLike, 
                             n_bootstrap: int, 
                             avg_block_length: float) -> ArrayLike:
        """Generate stationary bootstrap samples with random block lengths."""
        n = len(data)
        p = 1.0 / avg_block_length  # Probability of ending a block
        
        if self.use_gpu:
            bootstrap_samples = cp.zeros((n_bootstrap, n))
            for i in range(n_bootstrap):
                sample = []
                while len(sample) < n:
                    start_idx = cp.random.randint(0, n)
                    block_length = 1
                    while cp.random.random() > p and len(sample) + block_length < n:
                        block_length += 1
                    
                    block = []
                    for j in range(block_length):
                        idx = (start_idx + j) % n
                        block.append(float(data[idx]))
                    
                    sample.extend(block)
                bootstrap_samples[i] = cp.array(sample[:n])
        else:
            bootstrap_samples = np.zeros((n_bootstrap, n))
            for i in range(n_bootstrap):
                sample = []
                while len(sample) < n:
                    start_idx = np.random.randint(0, n)
                    block_length = 1
                    while np.random.random() > p and len(sample) + block_length < n:
                        block_length += 1
                    
                    block = []
                    for j in range(block_length):
                        idx = (start_idx + j) % n
                        block.append(data[idx])
                    
                    sample.extend(block)
                bootstrap_samples[i] = sample[:n]
        
        return bootstrap_samples
    
    def _compute_bootstrap_t_stats(self, 
                                  bootstrap_samples: ArrayLike, 
                                  null_mean: float) -> ArrayLike:
        """Compute t-statistics for bootstrap samples using GPU if available."""
        n_bootstrap, n_obs = bootstrap_samples.shape
        
        if self.use_gpu:
            # GPU computation
            means = self.xp.mean(bootstrap_samples, axis=1)
            stds = self.xp.std(bootstrap_samples, axis=1, ddof=1)
            
            # Avoid division by zero
            valid_mask = stds > 0
            t_stats = self.xp.zeros(n_bootstrap)
            t_stats[valid_mask] = (
                (means[valid_mask] - null_mean) / 
                (stds[valid_mask] / self.xp.sqrt(n_obs))
            )
        else:
            # CPU computation
            t_stats = np.zeros(n_bootstrap)
            for i in range(n_bootstrap):
                sample = bootstrap_samples[i]
                mean_val = np.mean(sample)
                std_val = np.std(sample, ddof=1)
                
                if std_val > 0:
                    t_stats[i] = (mean_val - null_mean) / (std_val / np.sqrt(n_obs))
                else:
                    t_stats[i] = 0.0
        
        return t_stats
    
    def _bootstrap_p_value(self, 
                          original_stat: float, 
                          bootstrap_stats: np.ndarray, 
                          alternative: str) -> float:
        """Calculate bootstrap p-value using SciPy."""
        if alternative == 'two-sided':
            p_value = np.mean(np.abs(bootstrap_stats) >= np.abs(original_stat))
        elif alternative == 'greater':
            p_value = np.mean(bootstrap_stats >= original_stat)
        elif alternative == 'less':
            p_value = np.mean(bootstrap_stats <= original_stat)
        else:
            raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")
        
        return float(p_value) 