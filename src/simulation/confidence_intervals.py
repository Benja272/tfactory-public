"""
Confidence Intervals for Bootstrap Statistics

This module provides various confidence interval methods for bootstrap distributions,
including bias-corrected and accelerated (BCa) intervals and percentile methods.
"""

import numpy as np
from typing import Tuple, Callable, Optional, Union
import warnings


class ConfidenceIntervals:
    """
    Computes confidence intervals for bootstrap statistics using various methods.
    
    Supports percentile, bias-corrected, and bias-corrected and accelerated (BCa) methods.
    """
    
    @staticmethod
    def percentile_interval(
        bootstrap_distribution: np.ndarray, 
        confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Compute percentile confidence interval.
        
        Args:
            bootstrap_distribution: Array of bootstrap statistics
            confidence_level: Confidence level (e.g., 0.95 for 95% CI)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        alpha = 1 - confidence_level
        lower_percentile = 100 * (alpha / 2)
        upper_percentile = 100 * (1 - alpha / 2)
        
        lower_bound = float(np.percentile(bootstrap_distribution, lower_percentile))
        upper_bound = float(np.percentile(bootstrap_distribution, upper_percentile))
        
        return lower_bound, upper_bound
    
    @staticmethod
    def bias_corrected_interval(
        bootstrap_distribution: np.ndarray,
        original_statistic: float,
        confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Compute bias-corrected confidence interval.
        
        Args:
            bootstrap_distribution: Array of bootstrap statistics
            original_statistic: Original statistic computed on the data
            confidence_level: Confidence level (e.g., 0.95 for 95% CI)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        # Calculate bias correction
        n_bootstrap = len(bootstrap_distribution)
        n_less = np.sum(bootstrap_distribution < original_statistic)
        z0 = _inverse_normal_cdf(n_less / n_bootstrap)
        
        # Calculate corrected percentiles
        alpha = 1 - confidence_level
        z_alpha = _inverse_normal_cdf(alpha / 2)
        z_1_alpha = _inverse_normal_cdf(1 - alpha / 2)
        
        # Apply bias correction
        lower_prob = _normal_cdf(2 * z0 + z_alpha)
        upper_prob = _normal_cdf(2 * z0 + z_1_alpha)
        
        # Clip probabilities to valid range
        lower_prob = np.clip(lower_prob, 0.001, 0.999)
        upper_prob = np.clip(upper_prob, 0.001, 0.999)
        
        lower_bound = float(np.percentile(bootstrap_distribution, 100 * lower_prob))
        upper_bound = float(np.percentile(bootstrap_distribution, 100 * upper_prob))
        
        return lower_bound, upper_bound
    
    @staticmethod
    def bca_interval(
        data: np.ndarray,
        statistic_func: Callable[[np.ndarray], float],
        bootstrap_distribution: np.ndarray,
        original_statistic: float,
        confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Compute bias-corrected and accelerated (BCa) confidence interval.
        
        Args:
            data: Original data array
            statistic_func: Function that computes the statistic
            bootstrap_distribution: Array of bootstrap statistics
            original_statistic: Original statistic computed on the data
            confidence_level: Confidence level (e.g., 0.95 for 95% CI)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        n = len(data)
        
        # Calculate bias correction (z0)
        n_bootstrap = len(bootstrap_distribution)
        n_less = np.sum(bootstrap_distribution < original_statistic)
        if n_less == 0:
            z0 = -np.inf
        elif n_less == n_bootstrap:
            z0 = np.inf
        else:
            z0 = _inverse_normal_cdf(n_less / n_bootstrap)
        
        # Calculate acceleration (a) using jackknife
        jackknife_stats = []
        for i in range(n):
            # Leave-one-out sample
            jackknife_sample = np.concatenate([data[:i], data[i+1:]])
            try:
                jack_stat = statistic_func(jackknife_sample)
                jackknife_stats.append(jack_stat)
            except (ValueError, ZeroDivisionError):
                # Handle edge cases where statistic can't be computed
                jackknife_stats.append(original_statistic)
        
        jackknife_stats = np.array(jackknife_stats)
        jackknife_mean = np.mean(jackknife_stats)
        
        # Calculate acceleration
        numerator = np.sum((jackknife_mean - jackknife_stats) ** 3)
        denominator = 6 * (np.sum((jackknife_mean - jackknife_stats) ** 2) ** 1.5)
        
        if abs(denominator) < 1e-10:
            a = 0.0  # No acceleration
        else:
            a = numerator / denominator
        
        # Calculate BCa percentiles
        alpha = 1 - confidence_level
        z_alpha = _inverse_normal_cdf(alpha / 2)
        z_1_alpha = _inverse_normal_cdf(1 - alpha / 2)
        
        # Apply bias and acceleration corrections
        lower_z = z0 + (z0 + z_alpha) / (1 - a * (z0 + z_alpha))
        upper_z = z0 + (z0 + z_1_alpha) / (1 - a * (z0 + z_1_alpha))
        
        lower_prob = _normal_cdf(float(lower_z))
        upper_prob = _normal_cdf(float(upper_z))
        
        # Clip probabilities to valid range
        lower_prob = np.clip(lower_prob, 0.001, 0.999)
        upper_prob = np.clip(upper_prob, 0.001, 0.999)
        
        lower_bound = float(np.percentile(bootstrap_distribution, 100 * lower_prob))
        upper_bound = float(np.percentile(bootstrap_distribution, 100 * upper_prob))
        
        return lower_bound, upper_bound
    
    @classmethod
    def compute_interval(
        cls,
        bootstrap_distribution: np.ndarray,
        method: str = 'percentile',
        confidence_level: float = 0.95,
        data: Optional[np.ndarray] = None,
        statistic_func: Optional[Callable[[np.ndarray], float]] = None,
        original_statistic: Optional[float] = None
    ) -> Tuple[float, float]:
        """
        Compute confidence interval using specified method.
        
        Args:
            bootstrap_distribution: Array of bootstrap statistics
            method: Method to use ('percentile', 'bc', 'bca')
            confidence_level: Confidence level (e.g., 0.95 for 95% CI)
            data: Original data (required for BCa)
            statistic_func: Function that computes statistic (required for BCa)
            original_statistic: Original statistic (required for BC and BCa)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if method == 'percentile':
            return cls.percentile_interval(bootstrap_distribution, confidence_level)
        
        elif method == 'bc':
            if original_statistic is None:
                raise ValueError("original_statistic required for bias-corrected interval")
            return cls.bias_corrected_interval(
                bootstrap_distribution, original_statistic, confidence_level
            )
        
        elif method == 'bca':
            if any(x is None for x in [data, statistic_func, original_statistic]):
                raise ValueError("data, statistic_func, and original_statistic required for BCa interval")
            # Type assertions since we checked for None above
            assert data is not None
            assert statistic_func is not None
            assert original_statistic is not None
            return cls.bca_interval(
                data, statistic_func, bootstrap_distribution, 
                original_statistic, confidence_level
            )
        
        else:
            raise ValueError(f"Unknown method: {method}. Use 'percentile', 'bc', or 'bca'")


def _normal_cdf(x: Union[float, np.floating]) -> float:
    """Approximate standard normal CDF using error function approximation."""
    x = float(x)  # Convert numpy types to float
    # Using a simple approximation for normal CDF
    # In production, would use scipy.stats.norm.cdf
    if x == 0:
        return 0.5
    elif x > 0:
        return 0.5 + 0.5 * _erf(x / np.sqrt(2))
    else:
        return 0.5 - 0.5 * _erf(-x / np.sqrt(2))


def _inverse_normal_cdf(p: float) -> float:
    """Approximate inverse normal CDF (quantile function)."""
    # Simple approximation using rational function
    # In production, would use scipy.stats.norm.ppf
    if p <= 0:
        return -np.inf
    elif p >= 1:
        return np.inf
    elif p == 0.5:
        return 0.0
    
    # Use Box-Muller-like approximation
    if p < 0.5:
        return -_inverse_normal_cdf(1 - p)
    
    # Rational approximation for p > 0.5
    t = np.sqrt(-2 * np.log(1 - p))
    return t - (2.515517 + 0.802853 * t + 0.010328 * t**2) / \
           (1 + 1.432788 * t + 0.189269 * t**2 + 0.001308 * t**3)


def _erf(x: float) -> float:
    """Approximate error function using series expansion."""
    # Simple approximation for error function
    # In production, would use scipy.special.erf
    a = 0.147
    return np.sign(x) * np.sqrt(1 - np.exp(-x**2 * (4/np.pi + a*x**2) / (1 + a*x**2))) 