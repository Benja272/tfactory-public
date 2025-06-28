"""
Confidence interval calculations for bootstrap analysis.

This module provides various methods for calculating confidence intervals
from bootstrap distributions, including percentile, bias-corrected (BC),
and bias-corrected and accelerated (BCa) methods.
"""

import numpy as np
from typing import Tuple, Optional, Callable, Dict
import scipy.stats as stats


class ConfidenceIntervals:
    """Methods for calculating confidence intervals from bootstrap distributions."""
    
    @staticmethod
    def percentile_interval(
        bootstrap_distribution: np.ndarray,
        confidence_level: float = 0.95,
        original_statistic: Optional[float] = None
    ) -> Tuple[float, float]:
        """
        Calculate percentile confidence interval.
        
        This is the simplest and most commonly used method.
        
        Args:
            bootstrap_distribution: Bootstrap samples of the statistic
            confidence_level: Confidence level (e.g., 0.95 for 95%)
            original_statistic: Original statistic (not used for percentile method)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if len(bootstrap_distribution) == 0:
            raise ValueError("Bootstrap distribution cannot be empty")
        
        alpha = 1 - confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        
        lower_bound = np.percentile(bootstrap_distribution, lower_percentile)
        upper_bound = np.percentile(bootstrap_distribution, upper_percentile)
        
        return float(lower_bound), float(upper_bound)
    
    @staticmethod
    def bias_corrected_interval(
        bootstrap_distribution: np.ndarray,
        original_statistic: float,
        confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Calculate bias-corrected (BC) confidence interval.
        
        Adjusts for bias in the bootstrap distribution.
        
        Args:
            bootstrap_distribution: Bootstrap samples of the statistic
            original_statistic: Original observed statistic
            confidence_level: Confidence level
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if len(bootstrap_distribution) == 0:
            raise ValueError("Bootstrap distribution cannot be empty")
        
        # Calculate bias correction factor
        p_less = np.mean(bootstrap_distribution < original_statistic)
        
        # Handle edge cases
        if p_less == 0:
            p_less = 0.5 / len(bootstrap_distribution)
        elif p_less == 1:
            p_less = 1 - 0.5 / len(bootstrap_distribution)
        
        # Use scipy for inverse normal CDF
        z0 = stats.norm.ppf(p_less)
        
        # Calculate adjusted percentiles
        alpha = 1 - confidence_level
        z_alpha_2 = stats.norm.ppf(alpha / 2)
        z_1_alpha_2 = stats.norm.ppf(1 - alpha / 2)
        
        # Bias-corrected percentiles using scipy's normal CDF
        p_lower = stats.norm.cdf(2 * z0 + z_alpha_2)
        p_upper = stats.norm.cdf(2 * z0 + z_1_alpha_2)
        
        # Convert to percentiles (0-100 scale)
        lower_percentile = p_lower * 100
        upper_percentile = p_upper * 100
        
        # Ensure percentiles are within valid range
        lower_percentile = np.clip(lower_percentile, 0.01, 99.99)
        upper_percentile = np.clip(upper_percentile, 0.01, 99.99)
        
        lower_bound = np.percentile(bootstrap_distribution, lower_percentile)
        upper_bound = np.percentile(bootstrap_distribution, upper_percentile)
        
        return float(lower_bound), float(upper_bound)
    
    @staticmethod
    def bca_interval(
        bootstrap_distribution: np.ndarray,
        original_statistic: float,
        data: np.ndarray,
        statistic_func: Optional[Callable[[np.ndarray], float]] = None,
        confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Calculate bias-corrected and accelerated (BCa) confidence interval.
        
        Most accurate method, adjusts for both bias and skewness.
        
        Args:
            bootstrap_distribution: Bootstrap samples of the statistic
            original_statistic: Original observed statistic
            data: Original data used for jackknife
            statistic_func: Function to compute the statistic
            confidence_level: Confidence level
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if len(bootstrap_distribution) == 0:
            raise ValueError("Bootstrap distribution cannot be empty")
        
        n = len(data)
        
        # Calculate bias correction factor (same as BC method)
        p_less = np.mean(bootstrap_distribution < original_statistic)
        
        # Handle edge cases
        if p_less == 0:
            p_less = 0.5 / len(bootstrap_distribution)
        elif p_less == 1:
            p_less = 1 - 0.5 / len(bootstrap_distribution)
        
        z0 = stats.norm.ppf(p_less)
        
        # Calculate acceleration factor using jackknife
        jackknife_values = np.zeros(n)
        for i in range(n):
            # Leave-one-out sample
            jackknife_sample = np.delete(data, i)
            if statistic_func is not None:
                jackknife_values[i] = statistic_func(jackknife_sample)
            else:
                raise ValueError("statistic_func cannot be None for BCa interval")
        
        # Mean of jackknife values
        jackknife_mean = np.mean(jackknife_values)
        
        # Acceleration factor
        numerator = np.sum((jackknife_mean - jackknife_values) ** 3)
        denominator = 6 * (np.sum((jackknife_mean - jackknife_values) ** 2) ** 1.5)
        
        if denominator != 0:
            a = numerator / denominator
        else:
            a = 0  # No acceleration if denominator is zero
        
        # Calculate adjusted percentiles
        alpha = 1 - confidence_level
        z_alpha_2 = stats.norm.ppf(alpha / 2)
        z_1_alpha_2 = stats.norm.ppf(1 - alpha / 2)
        
        # BCa adjustment using scipy's normal CDF
        p_lower = stats.norm.cdf(z0 + (z0 + z_alpha_2) / (1 - a * (z0 + z_alpha_2)))
        p_upper = stats.norm.cdf(z0 + (z0 + z_1_alpha_2) / (1 - a * (z0 + z_1_alpha_2)))
        
        # Convert to percentiles (0-100 scale)
        lower_percentile = p_lower * 100
        upper_percentile = p_upper * 100
        
        # Ensure percentiles are within valid range
        lower_percentile = np.clip(lower_percentile, 0.01, 99.99)
        upper_percentile = np.clip(upper_percentile, 0.01, 99.99)
        
        lower_bound = np.percentile(bootstrap_distribution, lower_percentile)
        upper_bound = np.percentile(bootstrap_distribution, upper_percentile)
        
        return float(lower_bound), float(upper_bound)
    
    @staticmethod
    def bootstrap_t_interval(
        bootstrap_distribution: np.ndarray,
        bootstrap_std_errors: np.ndarray,
        original_statistic: float,
        original_std_error: float,
        confidence_level: float = 0.95
    ) -> Tuple[float, float]:
        """
        Calculate bootstrap-t confidence interval.
        
        Uses the distribution of the studentized statistic.
        
        Args:
            bootstrap_distribution: Bootstrap samples of the statistic
            bootstrap_std_errors: Standard errors for each bootstrap sample
            original_statistic: Original observed statistic
            original_std_error: Standard error of original statistic
            confidence_level: Confidence level
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if len(bootstrap_distribution) == 0:
            raise ValueError("Bootstrap distribution cannot be empty")
        
        if len(bootstrap_distribution) != len(bootstrap_std_errors):
            raise ValueError("Bootstrap distribution and std errors must have same length")
        
        # Calculate studentized values
        # Avoid division by zero
        valid_indices = bootstrap_std_errors > 0
        t_values = np.zeros_like(bootstrap_distribution)
        t_values[valid_indices] = (
            (bootstrap_distribution[valid_indices] - original_statistic) / 
            bootstrap_std_errors[valid_indices]
        )
        
        # Get percentiles of t-distribution
        alpha = 1 - confidence_level
        lower_t = np.percentile(t_values[valid_indices], (alpha / 2) * 100)
        upper_t = np.percentile(t_values[valid_indices], (1 - alpha / 2) * 100)
        
        # Calculate confidence interval
        # Note: The formula is reversed because we're using the distribution of T
        lower_bound = original_statistic - upper_t * original_std_error
        upper_bound = original_statistic - lower_t * original_std_error
        
        return float(lower_bound), float(upper_bound)
    
    @staticmethod
    def compare_methods(
        bootstrap_distribution: np.ndarray,
        original_statistic: float,
        data: Optional[np.ndarray] = None,
        statistic_func: Optional[Callable[[np.ndarray], float]] = None,
        confidence_level: float = 0.95
    ) -> dict:
        """
        Compare different confidence interval methods.
        
        Args:
            bootstrap_distribution: Bootstrap samples
            original_statistic: Original statistic
            data: Original data (for BCa)
            statistic_func: Statistic function (for BCa)
            confidence_level: Confidence level
            
        Returns:
            Dictionary with results from different methods
        """
        results = {}
        
        # Percentile method
        results['percentile'] = ConfidenceIntervals.percentile_interval(
            bootstrap_distribution, confidence_level
        )
        
        # Bias-corrected method
        results['bias_corrected'] = ConfidenceIntervals.bias_corrected_interval(
            bootstrap_distribution, original_statistic, confidence_level
        )
        
        # BCa method (if data and statistic function provided)
        if data is not None and statistic_func is not None:
            results['bca'] = ConfidenceIntervals.bca_interval(
                bootstrap_distribution, original_statistic, 
                data, statistic_func, confidence_level
            )
        
        # Add interval widths for comparison
        interval_results = dict(results)  # Create a copy to avoid iteration issues
        for method, (lower, upper) in interval_results.items():
            results[f'{method}_width'] = upper - lower
        
        return results 