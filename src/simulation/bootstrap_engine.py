"""
Bootstrap Engine for Statistical Validation

This module provides the core bootstrap functionality with automatic method selection
based on autocorrelation analysis, SciPy integration, and selective GPU acceleration.
"""

import numpy as np
import cupy as cp
from dataclasses import dataclass
from typing import Tuple, Callable, Optional, Union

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
    and intelligent GPU acceleration for intensive parallel computations.
    
    Features:
    - Automatic bootstrap method selection based on autocorrelation
    - SciPy integration for all statistical calculations
    - Intelligent GPU acceleration (only for large-scale parallel operations)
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
            use_gpu: Whether to enable GPU acceleration
            autocorr_threshold: Threshold for switching to block bootstrap
            confidence_level: Default confidence level for intervals
            random_state: Random seed for reproducibility
        """
        self.use_gpu = use_gpu
        self.autocorr_threshold = autocorr_threshold
        self.confidence_level = confidence_level
        self.random_state = random_state
        
        # Initialize GPU if available
        if self.use_gpu:
            try:
                self.device = cp.cuda.Device()
                self.gpu_available = True
            except:
                self.gpu_available = False
                self.use_gpu = False
        else:
            self.gpu_available = False
        
        # Set random seeds
        if random_state is not None:
            np.random.seed(random_state)
            if self.gpu_available:
                cp.random.seed(random_state)
        
        # Initialize components
        self.autocorr_detector = AutocorrelationDetector()
        self.confidence_intervals = ConfidenceIntervals()
        self.statistical_tests = StatisticalTests()
    
    def _should_use_gpu(self, n_bootstrap: int, data_size: int) -> bool:
        """Simple GPU decision: use for large bootstrap operations only."""
        return self.gpu_available and n_bootstrap >= 1000
    
    def _to_device(self, array: np.ndarray, force_gpu: bool = False) -> ArrayLike:
        """Move array to GPU only if beneficial."""
        if (force_gpu or self.gpu_available) and self.use_gpu:
            return cp.asarray(array)
        return array
    
    def _to_cpu(self, array: ArrayLike) -> np.ndarray:
        """Move array back to CPU for final results."""
        if hasattr(array, 'get') and callable(getattr(array, 'get')):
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
        Uses GPU only for simple bootstrap with large n_bootstrap.
        
        Args:
            data: 1D array of data to resample
            n_bootstrap: Number of bootstrap samples
            method: Bootstrap method ('auto', 'simple', 'block', 'stationary')
            
        Returns:
            2D array where each row is a bootstrap sample
        """
        if method == 'auto':
            method = self.autocorr_detector.recommend_method(data, self.autocorr_threshold)
        
        if method == 'simple':
            # Use GPU for simple bootstrap if beneficial
            use_gpu = self._should_use_gpu(n_bootstrap, len(data))
            bootstrap_samples = self._simple_bootstrap(data, n_bootstrap, use_gpu)
        elif method == 'block':
            block_size = self.autocorr_detector.optimal_block_length(data)
            bootstrap_samples = self._block_bootstrap(data, n_bootstrap, block_size)
        elif method == 'stationary':
            avg_block_length = max(3, int(0.1 * len(data)))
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
        Bootstrap t-test with SciPy integration and simple GPU acceleration.
        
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
        
        # Original statistics using SciPy (CPU)
        t_test_result = self.statistical_tests.one_sample_ttest(returns, null_mean)
        original_t_stat = t_test_result['t_statistic']
        original_p_value = t_test_result['p_value']
        
        effect_size = self.statistical_tests.cohens_d(returns, null_mean=null_mean)
        
        power_result = self.statistical_tests.estimate_power(effect_size, sample_size=len(returns))
        power = power_result['power']
        
        sample_size_result = self.statistical_tests.estimate_power(effect_size, power=desired_power)
        sample_size_rec = int(sample_size_result['required_sample_size'])
        
        # Detect autocorrelation for method selection (CPU)
        autocorr = self.detect_autocorrelation(returns)
        
        # Determine actual method used
        if method == 'auto':
            actual_method = self.autocorr_detector.recommend_method(returns, self.autocorr_threshold)
        else:
            actual_method = method
        
        # Generate bootstrap distribution under null hypothesis (CPU)
        centered_data = returns - np.mean(returns) + null_mean
        bootstrap_samples = self.resample(centered_data, n_bootstrap, actual_method)
        
        # Calculate bootstrap t-statistics (GPU if large operation)
        use_gpu_for_stats = self._should_use_gpu(n_bootstrap, len(returns))
        bootstrap_t_stats = self._compute_bootstrap_t_stats(
            bootstrap_samples, null_mean, use_gpu_for_stats
        )
        
        # Bootstrap p-value (simple CPU operation)
        bootstrap_p_value = self._bootstrap_p_value(
            original_t_stat, bootstrap_t_stats, 'two-sided'
        )
        
        # Confidence interval for the mean (CPU)
        mean_bootstrap_dist = np.mean(bootstrap_samples, axis=1)
        returns_mean = float(np.mean(returns))
        
        if ci_method == 'bca':
            ci_lower, ci_upper = self.confidence_intervals.bca_interval(
                mean_bootstrap_dist, returns_mean, returns,
                statistic_func=np.mean, confidence_level=self.confidence_level
            )
        elif ci_method == 'bc':
            ci_lower, ci_upper = self.confidence_intervals.bias_corrected_interval(
                mean_bootstrap_dist, returns_mean, self.confidence_level
            )
        else:  # percentile
            ci_lower, ci_upper = self.confidence_intervals.percentile_interval(
                mean_bootstrap_dist, self.confidence_level
            )

        device_used = 'gpu' if use_gpu_for_stats else 'cpu'
        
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
            computation_device=device_used
        )
    
    def confidence_interval(self, 
                           statistic_func: Callable[[np.ndarray], float],
                           data: np.ndarray,
                           n_bootstrap: int = 5000,
                           method: str = 'bca',
                           bootstrap_method: str = 'auto') -> Tuple[float, float]:
        """
        Confidence intervals using SciPy and intelligent GPU acceleration.
        
        Args:
            statistic_func: Function that computes the statistic
            data: Original data array
            n_bootstrap: Number of bootstrap samples
            method: CI method ('percentile', 'bc', 'bca')
            bootstrap_method: Bootstrap resampling method
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        # Original statistic (CPU)
        original_stat = statistic_func(data)
        
        # Generate bootstrap distribution (GPU if beneficial)
        bootstrap_samples = self.resample(data, n_bootstrap, bootstrap_method)
        
        # Compute statistics for each bootstrap sample (CPU for custom functions)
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
                         data: np.ndarray, 
                         n_bootstrap: int,
                         use_gpu: bool = False) -> np.ndarray:
        """Generate simple bootstrap samples with intelligent GPU usage."""
        n = len(data)
        
        if use_gpu and self.gpu_available:
            # GPU implementation for large-scale parallel operations
            device_data = cp.asarray(data)
            indices = cp.random.choice(n, size=(n_bootstrap, n), replace=True)
            bootstrap_samples = device_data[indices]
            return self._to_cpu(bootstrap_samples)
        else:
            # CPU implementation for smaller operations
            bootstrap_samples = np.zeros((n_bootstrap, n))
            for i in range(n_bootstrap):
                indices = np.random.choice(n, size=n, replace=True)
                bootstrap_samples[i] = data[indices]
            return bootstrap_samples
    
    def _block_bootstrap(self, 
                        data: np.ndarray, 
                        n_bootstrap: int, 
                        block_size: int) -> np.ndarray:
        """Generate block bootstrap samples with intelligent GPU usage."""
        n = len(data)
        n_blocks_needed = int(np.ceil(n / block_size))
        
        # Block bootstrap is inherently sequential, keep on CPU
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
                             data: np.ndarray, 
                             n_bootstrap: int, 
                             avg_block_length: float) -> np.ndarray:
        """Generate stationary bootstrap samples with intelligent GPU usage."""
        n = len(data)
        p = 1.0 / avg_block_length  # Probability of ending a block
        
        # Stationary bootstrap is inherently sequential, keep on CPU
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
                                  bootstrap_samples: np.ndarray, 
                                  null_mean: float,
                                  use_gpu: bool = False) -> np.ndarray:
        """Compute t-statistics for bootstrap samples with intelligent GPU usage."""
        n_bootstrap, n_obs = bootstrap_samples.shape
        
        if use_gpu and self.gpu_available:
            # GPU implementation for large-scale parallel computation
            device_samples = cp.asarray(bootstrap_samples)
            means = cp.mean(device_samples, axis=1)
            stds = cp.std(device_samples, axis=1, ddof=1)
            
            # Avoid division by zero
            valid_mask = stds > 0
            t_stats = cp.zeros(n_bootstrap)
            t_stats[valid_mask] = (
                (means[valid_mask] - null_mean) / 
                (stds[valid_mask] / cp.sqrt(n_obs))
            )
            
            return self._to_cpu(t_stats)
        else:
            # CPU implementation for smaller operations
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
        """Calculate bootstrap p-value (CPU operation)."""
        
        if alternative == 'two-sided':
            p_value = np.mean(np.abs(bootstrap_stats) >= np.abs(original_stat))
        elif alternative == 'greater':
            p_value = np.mean(bootstrap_stats >= original_stat)
        elif alternative == 'less':
            p_value = np.mean(bootstrap_stats <= original_stat)
        else:
            raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")
        
        return float(p_value) 