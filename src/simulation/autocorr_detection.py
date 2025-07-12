"""
Autocorrelation detection for time series data.

This module provides methods to detect autocorrelation in time series,
which is crucial for selecting appropriate bootstrap methods.
Enhanced with financial-specific pattern detection.
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
from scipy.stats import ttest_ind
import warnings



class AutocorrelationDetector:
    """
    Detects autocorrelation in time series data with financial-specific enhancements.
    
    Features:
    - Standard autocorrelation detection (backward compatible)
    - ARCH/GARCH effect detection for volatility clustering
    - Leverage effect testing for asymmetric volatility
    - Extended lag testing for financial time series
    - Regime-aware autocorrelation analysis
    """
    
    @staticmethod
    def detect_autocorrelation(
        data: np.ndarray,
        max_lag: int = 10,
        financial_mode: bool = False
    ) -> Dict[str, Any]:
        """
        Detect autocorrelation in time series data.
        
        Args:
            data: Time series data
            max_lag: Maximum lag to test
            financial_mode: If True, uses financial-specific settings
            
        Returns:
            Dictionary with autocorrelation measures
        """
        if len(data) < 10:
            raise ValueError(f"Autocorrelation analysis requires minimum 10 observations for reliable estimates, "
                           f"got {len(data)}. Fewer observations produce unstable autocorrelation coefficients.")
        
        if len(data) < 20:
            warnings.warn(f"Autocorrelation analysis with {len(data)} observations may be unreliable. "
                         f"Autocorrelation function stabilizes with larger samples (recommended minimum: 20).",
                         UserWarning, stacklevel=2)
        
        n = len(data)
        
        # Enhanced lag selection for financial data
        if financial_mode:
            # Financial data: test up to n/2 to capture longer dependencies
            max_lag = min(max_lag, max(10, n // 2))
        else:
            # Original behavior for backward compatibility
            max_lag = min(max_lag, n // 4)
        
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
        
        result = {
            'first_order_acf': first_order_acf,
            'max_significant_lag': max(significant_lags) if significant_lags else 0,
            'num_significant_lags': len(significant_lags),
            'acf_values': acf_values.tolist()
        }
        
        # Add financial-specific analysis if requested
        if financial_mode:
            result.update(AutocorrelationDetector._financial_analysis(data, acf_values))
        
        return result
    
    @staticmethod
    def _financial_analysis(data: np.ndarray, acf_values: np.ndarray) -> Dict[str, Any]:
        """
        Perform financial-specific time series analysis.
        
        Args:
            data: Time series data (returns)
            acf_values: Autocorrelation function values
            
        Returns:
            Dictionary with financial-specific measures
        """
        financial_metrics = {}
        
        # Long-range autocorrelation (financial series often have longer dependencies)
        if len(acf_values) > 20:
            long_range_acf = np.mean(np.abs(acf_values[10:21]))  # lags 10-20
            financial_metrics['long_range_autocorr'] = float(long_range_acf)
        
        # Momentum vs mean reversion classification
        if len(acf_values) > 5:
            short_term_persistence = np.mean(acf_values[1:6])  # lags 1-5
            if short_term_persistence > 0.05:
                pattern = 'momentum'
            elif short_term_persistence < -0.05:
                pattern = 'mean_reversion'
            else:
                pattern = 'random_walk'
            financial_metrics['market_pattern'] = pattern
            financial_metrics['short_term_persistence'] = float(short_term_persistence)
        
        return financial_metrics
    
    @staticmethod
    def detect_arch_effects(
        data: np.ndarray,
        max_lag: int = 5
    ) -> Dict[str, Any]:
        """
        Detect ARCH/GARCH effects (volatility clustering) in financial returns.
        
        Args:
            data: Time series data (typically returns)
            max_lag: Maximum lag for ARCH test
            
        Returns:
            Dictionary with ARCH test results
        """
        if len(data) < max_lag + 5:
            return {
                'has_arch_effects': False,
                'reason': 'Insufficient data for ARCH testing',
                'arch_statistic': 0.0,
                'arch_p_value': 1.0
            }
        
        try:
            # Engle's ARCH test using squared residuals
            residuals = data - np.mean(data)
            squared_residuals = residuals ** 2
            
            # LM test for ARCH effects
            # Regress squared residuals on lagged squared residuals
            y = squared_residuals[max_lag:]
            X = np.column_stack([
                squared_residuals[max_lag-i-1:-i-1] for i in range(max_lag)
            ])
            
            # Add constant
            X = np.column_stack([np.ones(len(X)), X])
            
            # OLS regression
            try:
                beta = np.linalg.lstsq(X, y, rcond=None)[0]
                fitted = X @ beta
                residuals_arch = y - fitted
                
                # LM statistic
                n = len(y)
                ssr_restricted = np.sum((y - np.mean(y))**2)
                ssr_unrestricted = np.sum(residuals_arch**2)
                
                lm_statistic = n * (1 - ssr_unrestricted / ssr_restricted)
                
                # Chi-square p-value (approximate)
                from scipy.stats import chi2
                p_value = 1 - chi2.cdf(lm_statistic, df=max_lag)
                
                return {
                    'has_arch_effects': p_value < 0.05,
                    'arch_statistic': float(lm_statistic),
                    'arch_p_value': float(p_value),
                    'volatility_clustering_strength': float(np.std(squared_residuals) / np.mean(squared_residuals))
                }
                
            except np.linalg.LinAlgError:
                return {
                    'has_arch_effects': False,
                    'reason': 'Numerical issues in ARCH test',
                    'arch_statistic': 0.0,
                    'arch_p_value': 1.0
                }
                
        except Exception as e:
            return {
                'has_arch_effects': False,
                'reason': f'ARCH test failed: {str(e)}',
                'arch_statistic': 0.0,
                'arch_p_value': 1.0
            }
    
    @staticmethod
    def detect_leverage_effects(
        data: np.ndarray,
        window_size: int = 20
    ) -> Dict[str, Any]:
        """
        Detect leverage effects (asymmetric volatility response) in returns.
        
        Args:
            data: Time series data (returns)
            window_size: Window for volatility calculation
            
        Returns:
            Dictionary with leverage effect analysis
        """
        if len(data) < window_size * 2:
            return {
                'has_leverage_effects': False,
                'reason': 'Insufficient data for leverage testing',
                'leverage_ratio': 0.0,
                'asymmetry_p_value': 1.0
            }
        
        try:
            # Calculate rolling volatility
            volatility = np.array([
                np.std(data[i:i+window_size]) if i+window_size <= len(data) else np.nan
                for i in range(len(data)-window_size+1)
            ])
            
            # Align data
            aligned_returns = data[window_size-1:-1]  # One lag
            future_volatility = volatility[1:]  # Next period volatility
            
            # Remove NaN values
            valid_mask = ~(np.isnan(aligned_returns) | np.isnan(future_volatility))
            aligned_returns = aligned_returns[valid_mask]
            future_volatility = future_volatility[valid_mask]
            
            if len(aligned_returns) < 30:
                return {
                    'has_leverage_effects': False,
                    'reason': 'Insufficient valid data after preprocessing',
                    'leverage_ratio': 0.0,
                    'asymmetry_p_value': 1.0
                }
            
            # Separate positive and negative returns
            pos_mask = aligned_returns > 0
            neg_mask = aligned_returns < 0
            
            if not np.any(pos_mask) or not np.any(neg_mask):
                return {
                    'has_leverage_effects': False,
                    'reason': 'Insufficient positive or negative returns',
                    'leverage_ratio': 0.0,
                    'asymmetry_p_value': 1.0
                }
            
            # Calculate average volatility impact
            pos_vol_impact = np.mean(future_volatility[pos_mask])
            neg_vol_impact = np.mean(future_volatility[neg_mask])
            
            # Leverage ratio (negative returns should increase volatility more)
            leverage_ratio = neg_vol_impact / pos_vol_impact if pos_vol_impact > 0 else 1.0
            
            # Statistical test for asymmetry
            test_result = ttest_ind(
                future_volatility[neg_mask], 
                future_volatility[pos_mask],
                equal_var=False
            )
            p_val = test_result.__getattribute__('pvalue')
            # Extract values from test result
            
            return {
                'has_leverage_effects': leverage_ratio > 1.1 and p_val < 0.1,  # 10% significance
                'leverage_ratio': float(leverage_ratio),
                'asymmetry_p_value': float(p_val),
                'pos_vol_impact': float(pos_vol_impact),
                'neg_vol_impact': float(neg_vol_impact)
            }
            
        except Exception as e:
            return {
                'has_leverage_effects': False,
                'reason': f'Leverage test failed: {str(e)}',
                'leverage_ratio': 0.0,
                'asymmetry_p_value': 1.0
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
        if len(data) < max_lag + 5:
            raise ValueError(f"Ljung-Box test requires minimum {max_lag + 5} observations for {max_lag} lags "
                           f"to ensure reliable test statistics, got {len(data)}. Test asymptotic properties "
                           f"require sufficient degrees of freedom.")
        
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
        significance_level: float = 0.05,
        financial_mode: bool = False
    ) -> str:
        """
        Recommend bootstrap method based on autocorrelation analysis.
        Enhanced with financial-specific logic.
        
        Args:
            data: Time series data
            autocorr_threshold: Threshold for first-order autocorrelation
            significance_level: Significance level for Ljung-Box test
            financial_mode: If True, uses financial-specific method selection
            
        Returns:
            Recommended method: 'simple', 'block', 'stationary', or 'garch_bootstrap'
        """
        if len(data) < 10:
            raise ValueError(f"Bootstrap method recommendation requires minimum 10 observations for autocorrelation analysis, "
                           f"got {len(data)}. Cannot reliably assess temporal dependence structure with fewer observations.")
        
        if len(data) < 3:
            # Too few observations, default to simple
            return 'simple'
        
        try:
            # Basic autocorrelation analysis
            acf_results = AutocorrelationDetector.detect_autocorrelation(
                data, financial_mode=financial_mode
            )
            first_order_acf = abs(acf_results['first_order_acf'])
            
            # Enhanced lag testing for financial data
            if financial_mode:
                max_lag_test = min(20, len(data) // 2)  # Extended lag testing
            else:
                max_lag_test = min(10, len(data) // 4)  # Original behavior
            
            # Ljung-Box test
            lb_results = AutocorrelationDetector.ljung_box_test(
                data, max_lag=max_lag_test
            )
            lb_p_value = lb_results['min_p_value']
            
            # Financial-specific analysis
            if financial_mode:
                # Test for ARCH effects
                arch_results = AutocorrelationDetector.detect_arch_effects(data)
                has_arch = arch_results['has_arch_effects']
                
                # Test for leverage effects
                leverage_results = AutocorrelationDetector.detect_leverage_effects(data)
                has_leverage = leverage_results['has_leverage_effects']
                
                # Enhanced decision logic for financial data
                if has_arch and has_leverage:
                    return 'garch_bootstrap'  # Need GARCH-aware bootstrap
                elif has_arch or first_order_acf > autocorr_threshold * 2:
                    return 'stationary'  # Moderate dependence
                elif first_order_acf > autocorr_threshold or lb_p_value < significance_level:
                    return 'block'  # Standard temporal dependence
                else:
                    return 'simple'  # No significant dependence
            
            else:
                # Original logic for backward compatibility
                if first_order_acf < autocorr_threshold and lb_p_value > significance_level:
                    return 'simple'
                else:
                    return 'block'
                
        except Exception:
            # If any test fails, default to block (more conservative)
            return 'block'
    
    @staticmethod
    def financial_comprehensive_analysis(
        data: np.ndarray,
        regimes: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive financial time series analysis with all enhanced features.
        
        Args:
            data: Time series data (returns)
            regimes: Optional regime labels for regime-dependent analysis
            
        Returns:
            Dictionary with comprehensive financial analysis
        """
        if len(data) < 10:
            return {'error': 'Insufficient data for comprehensive analysis'}
        
        results = {}
        
        # Enhanced autocorrelation analysis
        autocorr_results = AutocorrelationDetector.detect_autocorrelation(
            data, financial_mode=True
        )
        results['autocorrelation'] = autocorr_results
        
        # ARCH/GARCH effects
        arch_results = AutocorrelationDetector.detect_arch_effects(data)
        results['arch_effects'] = arch_results
        
        # Leverage effects
        leverage_results = AutocorrelationDetector.detect_leverage_effects(data)
        results['leverage_effects'] = leverage_results
        
        # Enhanced method recommendation
        recommended_method = AutocorrelationDetector.recommend_method(
            data, financial_mode=True
        )
        results['recommended_bootstrap_method'] = recommended_method
        
        # Regime-dependent analysis if regimes provided
        if regimes is not None and len(np.unique(regimes)) > 1:
            regime_analysis = AutocorrelationDetector._analyze_regime_dependence(data, regimes)
            results['regime_dependence'] = regime_analysis
        
        # Financial risk indicators
        results['risk_indicators'] = {
            'volatility_clustering': arch_results['has_arch_effects'],
            'asymmetric_volatility': leverage_results['has_leverage_effects'],
            'temporal_dependence': autocorr_results['num_significant_lags'] > 2,
            'market_pattern': autocorr_results.get('market_pattern', 'unknown'),
            'bootstrap_complexity': recommended_method
        }
        
        return results
    
    @staticmethod
    def _analyze_regime_dependence(
        data: np.ndarray, 
        regimes: np.ndarray
    ) -> Dict[str, Any]:
        """
        Analyze if autocorrelation structure varies across market regimes.
        
        Args:
            data: Time series data
            regimes: Regime labels
            
        Returns:
            Dictionary with regime-dependent autocorrelation analysis
        """
        unique_regimes = np.unique(regimes)
        regime_autocorr = {}
        
        for regime in unique_regimes:
            regime_mask = regimes == regime
            regime_data = data[regime_mask]
            
            if len(regime_data) > 10:  # Minimum data for analysis
                autocorr_result = AutocorrelationDetector.detect_autocorrelation(regime_data)
                regime_autocorr[f'regime_{regime}'] = {
                    'first_order_acf': autocorr_result['first_order_acf'],
                    'significant_lags': autocorr_result['num_significant_lags'],
                    'sample_size': len(regime_data)
                }
        
        # Test for heterogeneity across regimes
        if len(regime_autocorr) >= 2:
            acf_values = [r['first_order_acf'] for r in regime_autocorr.values()]
            heterogeneity_measure = np.std(acf_values)
            
            return {
                'regime_autocorrelations': regime_autocorr,
                'heterogeneity_measure': float(heterogeneity_measure),
                'is_regime_dependent': heterogeneity_measure > 0.05
            }
        
        return {
            'regime_autocorrelations': regime_autocorr,
            'heterogeneity_measure': 0.0,
            'is_regime_dependent': False
        }
    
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