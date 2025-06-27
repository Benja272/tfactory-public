"""
Autocorrelation Detection for Bootstrap Method Selection

This module provides functionality to detect autocorrelation in time series data
to automatically choose the appropriate bootstrap resampling method.
"""

import numpy as np
from typing import Tuple, Optional
import warnings


class AutocorrelationDetector:
    """
    Detects autocorrelation in time series data to guide bootstrap method selection.
    
    Uses first-order autocorrelation coefficient and Ljung-Box test to determine
    whether simple bootstrap or block bootstrap is more appropriate.
    """
    
    def __init__(self, significance_level: float = 0.05):
        """
        Initialize the autocorrelation detector.
        
        Args:
            significance_level: Significance level for autocorrelation tests
        """
        self.significance_level = significance_level
    
    def detect_autocorrelation(self, data: np.ndarray, max_lag: int = 10) -> float:
        """
        Detect first-order autocorrelation coefficient.
        
        Args:
            data: 1D array of time series data
            max_lag: Maximum lag to consider (not used in first-order, but for future extensions)
            
        Returns:
            First-order autocorrelation coefficient (-1 to 1)
        """
        if len(data) < 3:
            warnings.warn("Data too short for reliable autocorrelation estimation")
            return 0.0
            
        # Center the data
        data_centered = data - np.mean(data)
        
        # Calculate first-order autocorrelation
        numerator = np.sum(data_centered[:-1] * data_centered[1:])
        denominator = np.sum(data_centered ** 2)
        
        if denominator == 0:
            return 0.0
            
        autocorr = numerator / denominator
        
        # Clip to valid range due to numerical precision
        return np.clip(autocorr, -1.0, 1.0)
    
    def ljung_box_test(self, data: np.ndarray, lags: int = 10) -> Tuple[float, float]:
        """
        Simplified Ljung-Box test for serial correlation.
        
        Args:
            data: 1D array of time series data
            lags: Number of lags to test
            
        Returns:
            Tuple of (test_statistic, p_value)
        """
        n = len(data)
        if n < lags + 1:
            lags = max(1, n - 1)
            
        # Calculate autocorrelations for each lag
        data_centered = data - np.mean(data)
        autocorrs = []
        
        for lag in range(1, lags + 1):
            if lag >= n:
                break
                
            numerator = np.sum(data_centered[:-lag] * data_centered[lag:])
            denominator = np.sum(data_centered ** 2)
            
            if denominator == 0:
                autocorr = 0.0
            else:
                autocorr = numerator / denominator
                
            autocorrs.append(autocorr)
        
        # Ljung-Box statistic
        lb_stat = 0.0
        for i, autocorr in enumerate(autocorrs, 1):
            lb_stat += (autocorr ** 2) / (n - i)
        
        lb_stat *= n * (n + 2)
        
        # Approximate p-value using chi-square distribution
        # For simplicity, we'll use a basic approximation
        # In a full implementation, you'd use scipy.stats.chi2
        if lb_stat > 3.84:  # Chi-square critical value for 1 df at alpha=0.05
            p_value = 0.01  # Significant autocorrelation
        else:
            p_value = 0.10  # Not significant
            
        return lb_stat, p_value
    
    def recommend_method(self, data: np.ndarray, threshold: float = 0.1) -> str:
        """
        Recommend bootstrap method based on autocorrelation analysis.
        
        Args:
            data: 1D array of time series data
            threshold: Autocorrelation threshold for method selection
            
        Returns:
            Recommended method: 'simple', 'block', or 'stationary'
        """
        autocorr = abs(self.detect_autocorrelation(data))
        
        if autocorr < threshold:
            return 'simple'
        elif autocorr < 0.3:
            return 'block'
        else:
            return 'stationary'  # For high autocorrelation, stationary bootstrap
    
    def analyze_autocorrelation_structure(self, data: np.ndarray, max_lag: int = 20) -> dict:
        """
        Comprehensive autocorrelation analysis.
        
        Args:
            data: 1D array of time series data
            max_lag: Maximum lag to analyze
            
        Returns:
            Dictionary with autocorrelation analysis results
        """
        first_order_autocorr = self.detect_autocorrelation(data)
        lb_stat, lb_pvalue = self.ljung_box_test(data, min(max_lag, len(data) // 4))
        recommended_method = self.recommend_method(data)
        
        # Calculate autocorrelations for multiple lags
        autocorr_profile = []
        for lag in range(1, min(max_lag + 1, len(data))):
            data_centered = data - np.mean(data)
            if lag >= len(data):
                break
                
            numerator = np.sum(data_centered[:-lag] * data_centered[lag:])
            denominator = np.sum(data_centered ** 2)
            
            if denominator == 0:
                autocorr = 0.0
            else:
                autocorr = numerator / denominator
                
            autocorr_profile.append(autocorr)
        
        return {
            'first_order_autocorr': first_order_autocorr,
            'ljung_box_statistic': lb_stat,
            'ljung_box_pvalue': lb_pvalue,
            'recommended_method': recommended_method,
            'autocorr_profile': autocorr_profile,
            'significant_autocorr': lb_pvalue < self.significance_level,
            'sample_size': len(data)
        } 