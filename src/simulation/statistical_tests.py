"""
Statistical Tests for Bootstrap Analysis

This module provides statistical test functions including t-tests, effect size calculations,
and power analysis for bootstrap-based inference.
"""

import numpy as np
from typing import Tuple, Optional
import warnings


class StatisticalTests:
    """
    Statistical test functions for bootstrap analysis.
    
    Provides t-tests, effect size calculations (Cohen's d), and power analysis.
    """
    
    @staticmethod
    def one_sample_ttest(data: np.ndarray, null_mean: float = 0.0) -> Tuple[float, float]:
        """
        Perform one-sample t-test.
        
        Args:
            data: 1D array of sample data
            null_mean: Null hypothesis mean value
            
        Returns:
            Tuple of (t_statistic, p_value)
        """
        if len(data) == 0:
            raise ValueError("Data array cannot be empty")
        
        n = len(data)
        sample_mean = np.mean(data)
        sample_std = np.std(data, ddof=1)  # Sample standard deviation
        
        if sample_std == 0:
            # All values are identical
            if sample_mean == null_mean:
                return 0.0, 1.0
            else:
                return np.inf if sample_mean > null_mean else -np.inf, 0.0
        
        # Calculate t-statistic
        t_stat = (sample_mean - null_mean) / (sample_std / np.sqrt(n))
        
        # Approximate p-value for two-tailed test
        # In production, would use scipy.stats.t.sf
        p_value = StatisticalTests._t_test_p_value(t_stat, n - 1)
        
        return float(t_stat), float(p_value)
    
    @staticmethod
    def cohens_d(data: np.ndarray, null_mean: float = 0.0) -> float:
        """
        Calculate Cohen's d effect size.
        
        Args:
            data: 1D array of sample data
            null_mean: Reference mean for effect size calculation
            
        Returns:
            Cohen's d effect size
        """
        if len(data) == 0:
            raise ValueError("Data array cannot be empty")
        
        sample_mean = np.mean(data)
        sample_std = np.std(data, ddof=1)
        
        if sample_std == 0:
            return 0.0 if sample_mean == null_mean else np.inf
        
        return float((sample_mean - null_mean) / sample_std)
    
    @staticmethod
    def estimate_power(
        effect_size: float, 
        sample_size: int, 
        alpha: float = 0.05
    ) -> float:
        """
        Estimate statistical power for one-sample t-test.
        
        Args:
            effect_size: Cohen's d effect size
            sample_size: Sample size
            alpha: Significance level
            
        Returns:
            Estimated statistical power (0-1)
        """
        if sample_size <= 1:
            return 0.0
        
        # Critical t-value for two-tailed test
        t_critical = StatisticalTests._t_critical(alpha / 2, sample_size - 1)
        
        # Non-central parameter
        delta = effect_size * np.sqrt(sample_size)
        
        # Approximate power calculation
        # This is a simplified approximation; exact calculation requires non-central t-distribution
        if abs(delta) > 5:  # Very large effect
            return 0.99
        elif abs(delta) < 0.1:  # Very small effect
            return alpha  # Power approaches Type I error rate
        else:
            # Approximate power using normal approximation
            z_critical = StatisticalTests._normal_critical(alpha / 2)
            power = 1 - StatisticalTests._normal_cdf(z_critical - abs(delta))
            return min(0.99, max(alpha, float(power)))
    
    @staticmethod
    def recommend_sample_size(
        effect_size: float, 
        desired_power: float = 0.8, 
        alpha: float = 0.05
    ) -> int:
        """
        Recommend sample size for desired statistical power.
        
        Args:
            effect_size: Expected Cohen's d effect size
            desired_power: Desired statistical power (e.g., 0.8 for 80%)
            alpha: Significance level
            
        Returns:
            Recommended sample size
        """
        if abs(effect_size) < 0.01:  # Very small effect
            return 10000  # Large sample needed
        
        # Approximate sample size calculation
        z_alpha = StatisticalTests._normal_critical(alpha / 2)
        z_beta = StatisticalTests._normal_critical(1 - desired_power)
        
        n_approx = ((z_alpha + z_beta) / effect_size) ** 2
        
        # Add some margin and ensure minimum sample size
        n_recommended = max(10, int(n_approx * 1.1) + 5)
        
        return n_recommended
    
    @staticmethod
    def bootstrap_p_value(
        original_statistic: float,
        bootstrap_distribution: np.ndarray,
        test_type: str = 'two-tailed'
    ) -> float:
        """
        Calculate p-value from bootstrap distribution.
        
        Args:
            original_statistic: Original test statistic
            bootstrap_distribution: Bootstrap distribution under null hypothesis
            test_type: Type of test ('two-tailed', 'greater', 'less')
            
        Returns:
            Bootstrap-based p-value
        """
        n_bootstrap = len(bootstrap_distribution)
        
        if test_type == 'two-tailed':
            # Count statistics more extreme than observed (in either direction)
            n_extreme = np.sum(np.abs(bootstrap_distribution) >= np.abs(original_statistic))
        elif test_type == 'greater':
            # Count statistics greater than or equal to observed
            n_extreme = np.sum(bootstrap_distribution >= original_statistic)
        elif test_type == 'less':
            # Count statistics less than or equal to observed
            n_extreme = np.sum(bootstrap_distribution <= original_statistic)
        else:
            raise ValueError("test_type must be 'two-tailed', 'greater', or 'less'")
        
        # Add small correction to avoid p=0
        p_value = (n_extreme + 1) / (n_bootstrap + 1)
        
        return float(p_value)
    
    @staticmethod
    def _t_test_p_value(t_stat: float, df: int) -> float:
        """Approximate p-value for t-test (two-tailed)."""
        # Simple approximation using normal distribution for large df
        if df > 30:
            return 2 * (1 - StatisticalTests._normal_cdf(abs(t_stat)))
        else:
            # More conservative for small samples
            z_equiv = abs(t_stat) * np.sqrt(df / (df + t_stat**2))
            return 2 * (1 - StatisticalTests._normal_cdf(z_equiv))
    
    @staticmethod
    def _t_critical(alpha: float, df: int) -> float:
        """Approximate critical t-value."""
        # Simple approximation
        if df > 30:
            return StatisticalTests._normal_critical(alpha)
        else:
            # Add correction for small samples
            z_crit = StatisticalTests._normal_critical(alpha)
            return z_crit * (1 + (z_crit**2 + 1) / (4 * df))
    
    @staticmethod
    def _normal_cdf(x: float) -> float:
        """Approximate standard normal CDF."""
        # Simple approximation for normal CDF
        if x == 0:
            return 0.5
        elif x > 0:
            return 0.5 + 0.5 * np.tanh(0.7978845608 * x)  # Approximation
        else:
            return 0.5 - 0.5 * np.tanh(-0.7978845608 * x)
    
    @staticmethod
    def _normal_critical(alpha: float) -> float:
        """Approximate critical z-value."""
        # Simple approximation for normal quantiles
        if alpha <= 0.001:
            return 3.29
        elif alpha <= 0.01:
            return 2.58
        elif alpha <= 0.025:
            return 1.96
        elif alpha <= 0.05:
            return 1.645
        elif alpha <= 0.1:
            return 1.28
        else:
            return 0.674  # Approximate for alpha = 0.25 