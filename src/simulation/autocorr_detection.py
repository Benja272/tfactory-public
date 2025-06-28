"""
Autocorrelation detection for time series data.

This module provides methods to detect autocorrelation in time series,
which is crucial for selecting appropriate bootstrap methods.
"""

import numpy as np
from typing import Dict, Tuple, Optional, Any, Union
import scipy.stats as stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf


class AutocorrelationDetector:
    """Detects autocorrelation in time series data."""
    
    @staticmethod
    def detect_autocorrelation(
        data: np.ndarray,
        max_lag: int = 10
    ) -> Dict[str, Any]:
        """
        Detect autocorrelation in time series data.
        
        Args:
            data: Time series data
            max_lag: Maximum lag to test
            
        Returns:
            Dictionary with autocorrelation measures
        """
        if len(data) < 3:
            raise ValueError("Need at least 3 observations for autocorrelation analysis")
        
        n = len(data)
        max_lag = min(max_lag, n // 4)  # Limit lag to 1/4 of series length
        
        # Calculate autocorrelation function using statsmodels
        acf_result = acf(data, nlags=max_lag, alpha=0.05)
        
        # Handle different return types from statsmodels
        if isinstance(acf_result, tuple):
            acf_values = acf_result[0]
            confint = acf_result[1] if len(acf_result) > 1 else None
        else:
            acf_values = acf_result
            confint = None
        
        # First-order autocorrelation
        first_order_acf = float(acf_values[1]) if len(acf_values) > 1 else 0.0
        
        # Find significant lags (outside confidence interval)
        significant_lags = []
        if confint is not None:
            for lag in range(1, len(acf_values)):
                if lag < len(confint) and (acf_values[lag] < confint[lag][0] or acf_values[lag] > confint[lag][1]):
                    significant_lags.append(lag)
        
        return {
            'first_order_acf': first_order_acf,
            'max_significant_lag': max(significant_lags) if significant_lags else 0,
            'num_significant_lags': len(significant_lags),
            'acf_values': acf_values.tolist()
        }
    
    @staticmethod
    def ljung_box_test(
        data: np.ndarray,
        max_lag: int = 10,
        return_df: bool = False
    ) -> Dict[str, Any]:
        """
        Perform Ljung-Box test for autocorrelation using statsmodels.
        
        Args:
            data: Time series data
            max_lag: Maximum lag to test
            return_df: Whether to return full dataframe
            
        Returns:
            Dictionary with test results
        """
        if len(data) < max_lag + 1:
            raise ValueError(f"Need at least {max_lag + 1} observations for Ljung-Box test with {max_lag} lags")
        
        # Use statsmodels implementation
        result = acorr_ljungbox(data, lags=max_lag, return_df=return_df)
        
        if return_df:
            # Return the full dataframe
            df = result
            return {
                'dataframe': df,
                'min_p_value': float(df['lb_pvalue'].min()) if 'lb_pvalue' in df.columns else 0.0,
                'max_statistic': float(df['lb_stat'].max()) if 'lb_stat' in df.columns else 0.0
            }
        else:
            # statsmodels returns a DataFrame by default, extract values
            if hasattr(result, 'iloc'):
                # It's a DataFrame, extract the last row values
                lb_stat = result['lb_stat'].iloc[-1]
                lb_pvalue = result['lb_pvalue'].iloc[-1]
                min_p_value = result['lb_pvalue'].min()
                max_statistic = result['lb_stat'].max()
            else:
                # Handle unexpected return format
                raise ValueError("Unexpected return format from acorr_ljungbox")
                
            return {
                'statistic': float(lb_stat),
                'p_value': float(lb_pvalue),
                'min_p_value': float(min_p_value),
                'max_statistic': float(max_statistic)
            }
    
    @staticmethod
    def recommend_method(
        data: np.ndarray,
        autocorr_threshold: float = 0.1,
        significance_level: float = 0.05
    ) -> str:
        """
        Recommend bootstrap method based on autocorrelation analysis.
        
        Args:
            data: Time series data
            autocorr_threshold: Threshold for first-order autocorrelation
            significance_level: Significance level for Ljung-Box test
            
        Returns:
            Recommended method: 'simple' or 'block'
        """
        if len(data) < 3:
            # Too few observations, default to simple
            return 'simple'
        
        try:
            # Detect autocorrelation
            acf_results = AutocorrelationDetector.detect_autocorrelation(data)
            first_order_acf = abs(acf_results['first_order_acf'])
            
            # Ljung-Box test
            lb_results = AutocorrelationDetector.ljung_box_test(
                data, max_lag=min(10, len(data) // 4)
            )
            lb_p_value = lb_results['min_p_value']
            
            # Recommend based on both tests
            if first_order_acf < autocorr_threshold and lb_p_value > significance_level:
                return 'simple'
            else:
                return 'block'
                
        except Exception:
            # If any test fails, default to block (more conservative)
            return 'block'
    
    @staticmethod
    def optimal_block_length(data: np.ndarray) -> int:
        """
        Estimate optimal block length for block bootstrap.
        
        Uses the method of Politis & White (2004) via statsmodels.
        
        Args:
            data: Time series data
            
        Returns:
            Optimal block length
        """
        n = len(data)
        
        if n < 10:
            return max(2, n // 3)
        
        try:
            # Use statsmodels optimal block length calculation
            from statsmodels.tsa.stattools import acovf
            
            # Calculate autocovariances
            c = acovf(data, fft=True)
            
            # Find first negative autocorrelation
            first_negative = np.where(c < 0)[0]
            if len(first_negative) > 0:
                m = first_negative[0]
            else:
                m = len(c) - 1
            
            # Estimate using Politis & White formula
            # Simplified version of their method
            g = 0
            for k in range(1, m):
                g += (1 - k/m) * abs(c[k])
            
            if c[0] > 0:
                b_opt = int(np.ceil((2 * g / c[0])**(1/3) * n**(1/3)))
            else:
                b_opt = int(np.ceil(n**(1/3)))
            
            # Ensure reasonable bounds
            return max(2, min(b_opt, n // 2))
            
        except Exception:
            # Fallback to simple rule of thumb
            return int(np.ceil(n**(1/3)))
    
    @staticmethod
    def analyze_series(data: np.ndarray) -> Dict[str, Any]:
        """
        Comprehensive analysis of time series properties.
        
        Args:
            data: Time series data
            
        Returns:
            Dictionary with comprehensive analysis results
        """
        if len(data) < 3:
            return {
                'method_recommendation': 'simple',
                'reason': 'Insufficient data for autocorrelation analysis',
                'series_length': len(data)
            }
        
        results: Dict[str, Any] = {}
        
        # Basic statistics
        results['series_length'] = len(data)
        results['mean'] = float(np.mean(data))
        results['std'] = float(np.std(data, ddof=1))
        
        # Autocorrelation analysis
        acf_results = AutocorrelationDetector.detect_autocorrelation(data)
        results['first_order_acf'] = acf_results['first_order_acf']
        results['num_significant_lags'] = acf_results['num_significant_lags']
        
        # Ljung-Box test
        lb_results = AutocorrelationDetector.ljung_box_test(data)
        results['ljung_box_p_value'] = lb_results['p_value']
        results['ljung_box_statistic'] = lb_results['statistic']
        
        # Method recommendation
        method = AutocorrelationDetector.recommend_method(data)
        results['method_recommendation'] = method
        
        # Optimal block length (if block method recommended)
        if method == 'block':
            results['optimal_block_length'] = AutocorrelationDetector.optimal_block_length(data)
        
        # Stationarity test (ADF)
        try:
            from statsmodels.tsa.stattools import adfuller
            adf_result = adfuller(data, autolag='AIC')
            results['adf_statistic'] = float(adf_result[0])
            results['adf_p_value'] = float(adf_result[1])
            results['is_stationary'] = adf_result[1] < 0.05
        except Exception:
            results['is_stationary'] = None
        
        return results 