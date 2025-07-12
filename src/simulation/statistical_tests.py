"""
Statistical tests for bootstrap analysis.

This module provides common statistical tests used in bootstrap analysis,
including t-tests, effect size calculations, and power analysis.
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any
import scipy.stats as stats
import statsmodels.stats.power as smp
import warnings



class StatisticalTests:
    """Common statistical tests for bootstrap analysis."""
    
    @staticmethod
    def one_sample_ttest(
        sample: np.ndarray, 
        null_mean: float = 0.0,
        alternative: str = 'two-sided'
    ) -> Dict[str, float]:
        """
        Perform one-sample t-test using scipy.
        
        Args:
            sample: Sample data
            null_mean: Null hypothesis mean
            alternative: 'two-sided', 'greater', or 'less'
            
        Returns:
            Dictionary with t-statistic, p-value, degrees of freedom
        """
        if len(sample) == 0:
            raise ValueError("Sample cannot be empty")
        
        # Minimum sample size validation for reliable t-test
        if len(sample) < 5:
            raise ValueError(f"One-sample t-test requires minimum 5 observations for basic statistical validity, "
                           f"got {len(sample)}. T-distribution assumptions invalid with fewer observations.")
        
        if len(sample) < 20:
            warnings.warn(f"One-sample t-test with {len(sample)} observations may produce unreliable results. "
                         f"T-distribution approximation improves with larger samples (recommended minimum: 20).",
                         UserWarning, stacklevel=2)
        
        # Use scipy's ttest_1samp directly
        result = stats.ttest_1samp(sample, null_mean, alternative=alternative)
        return {
            't_statistic': float(result.__getattribute__('statistic')),
            'p_value': float(result.__getattribute__('pvalue')),
            'degrees_of_freedom': len(sample) - 1,
            'sample_mean': float(np.mean(sample)),
            'sample_std': float(np.std(sample, ddof=1)),
            'null_mean': null_mean
        }
    
    @staticmethod
    def cohens_d(
        sample1: np.ndarray, 
        sample2: Optional[np.ndarray] = None,
        null_mean: float = 0.0
    ) -> float:
        """
        Calculate Cohen's d effect size.
        
        For one sample: d = (mean - null_mean) / std
        For two samples: d = (mean1 - mean2) / pooled_std
        
        Args:
            sample1: First sample
            sample2: Second sample (optional)
            null_mean: Null hypothesis mean (for one-sample)
            
        Returns:
            Cohen's d effect size
        """
        # Minimum sample size validation for stable effect size estimates
        if sample2 is None:
            # One-sample effect size
            if len(sample1) < 25:
                warnings.warn(f"Cohen's d calculation with {len(sample1)} observations may be unstable. "
                             f"Effect size estimates stabilize with larger samples (recommended minimum: 25).",
                             UserWarning, stacklevel=2)
            
            mean_diff = np.mean(sample1) - null_mean
            std = np.std(sample1, ddof=1)
            
            if std == 0:
                return 0.0
            
            return float(mean_diff / std)
        else:
            # Two-sample effect size
            if len(sample1) < 25 or len(sample2) < 25:
                warnings.warn(f"Cohen's d calculation with samples of size {len(sample1)}, {len(sample2)} may be unstable. "
                             f"Effect size estimates improve with larger samples (recommended minimum: 25 per group).",
                             UserWarning, stacklevel=2)
            
            n1, n2 = len(sample1), len(sample2)
            mean1, mean2 = np.mean(sample1), np.mean(sample2)
            var1, var2 = np.var(sample1, ddof=1), np.var(sample2, ddof=1)
            
            # Pooled standard deviation
            pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
            pooled_std = np.sqrt(pooled_var)
            
            if pooled_std == 0:
                return 0.0
            
            return float((mean1 - mean2) / pooled_std)
    
    @staticmethod
    def estimate_power(
        effect_size: float,
        alpha: float = 0.05,
        sample_size: Optional[int] = None,
        power: Optional[float] = None,
        test_type: str = 'one_sample'
    ) -> Dict[str, Any]:
        """
        Estimate statistical power or required sample size using statsmodels.
        
        Args:
            effect_size: Cohen's d effect size
            alpha: Significance level
            sample_size: Sample size (if calculating power)
            power: Desired power (if calculating sample size)
            test_type: 'one_sample' or 'two_sample'
            
        Returns:
            Dictionary with power analysis results
        """
        if sample_size is None and power is None:
            raise ValueError("Either sample_size or power must be specified")
        
        if test_type == 'one_sample':
            if sample_size is not None:
                # Calculate power given sample size
                calculated_power = smp.ttest_power(
                    effect_size, sample_size, alpha, alternative='two-sided'
                )
                return {
                    'power': float(calculated_power),
                    'effect_size': effect_size,
                    'alpha': alpha,
                    'sample_size': sample_size
                }
            else:
                # Calculate required sample size given power
                required_n = smp.tt_solve_power(
                    effect_size=effect_size,
                    alpha=alpha,
                    power=power,
                    alternative='two-sided'
                )
                return {
                    'required_sample_size': int(np.ceil(required_n)),
                    'effect_size': effect_size,
                    'alpha': alpha,
                    'power': float(power) if power is not None else 0.0
                }
        
        elif test_type == 'two_sample':
            if sample_size is not None:
                # Calculate power for two-sample test
                calculated_power = smp.ttest_power(
                    effect_size, sample_size/2, alpha, alternative='two-sided'
                )
                return {
                    'power': float(calculated_power),
                    'effect_size': effect_size,
                    'alpha': alpha,
                    'sample_size_per_group': sample_size // 2
                }
            else:
                # Calculate required sample size for two-sample test
                required_n_per_group = smp.tt_solve_power(
                    effect_size=effect_size,
                    alpha=alpha,
                    power=power,
                    alternative='two-sided'
                )
                return {
                    'required_sample_size_per_group': int(np.ceil(required_n_per_group)),
                    'total_sample_size': int(np.ceil(required_n_per_group)) * 2,
                    'effect_size': effect_size,
                    'alpha': alpha,
                    'power': float(power) if power is not None else 0.0
                }
        
        else:
            raise ValueError("test_type must be 'one_sample' or 'two_sample'")
    
    @staticmethod
    def confidence_interval(
        sample: np.ndarray,
        confidence: float = 0.95
    ) -> Tuple[float, float]:
        """
        Calculate confidence interval for mean using scipy.
        
        Args:
            sample: Sample data
            confidence: Confidence level (e.g., 0.95 for 95%)
            
        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        if len(sample) == 0:
            raise ValueError("Sample cannot be empty")
        
        mean = np.mean(sample)
        sem = stats.sem(sample)  # Standard error of mean
        
        # Use t-distribution for confidence interval
        df = len(sample) - 1
        interval = stats.t.interval(confidence, df, loc=mean, scale=sem)
        
        return (float(interval[0]), float(interval[1]))
    
    @staticmethod
    def normality_test(sample: np.ndarray) -> Dict[str, float]:
        """
        Test for normality using multiple methods.
        
        Args:
            sample: Sample data
            
        Returns:
            Dictionary with test statistics and p-values
        """
        if len(sample) < 8:
            raise ValueError(f"Normality tests require minimum 8 observations for basic statistical validity, "
                           f"got {len(sample)}. Test statistics unreliable with smaller samples.")
        
        if len(sample) < 3:
            raise ValueError("Sample size must be at least 3 for normality tests")
        
        results = {}
        
        # Shapiro-Wilk test (good for small samples)
        if len(sample) <= 5000:
            shapiro_stat, shapiro_p = stats.shapiro(sample)
            results['shapiro_wilk'] = {
                'statistic': float(shapiro_stat),
                'p_value': float(shapiro_p)
            }
        
        # Anderson-Darling test
        anderson_result = stats.anderson(sample, dist='norm')
        results['anderson_darling'] = {
            'statistic': float(anderson_result.__getattribute__('statistic')),
            'critical_values': anderson_result.__getattribute__('critical_values').tolist(),
            'significance_levels': anderson_result.__getattribute__('significance_level').tolist()
        }
        
        # Jarque-Bera test (good for large samples)
        if len(sample) >= 20:
            jb_result = stats.jarque_bera(sample)
            results['jarque_bera'] = {
                'statistic': float(jb_result.__getattribute__('statistic')),
                'p_value': float(jb_result.__getattribute__('pvalue'))
            }
        
        return results
    
    @staticmethod
    def compare_distributions(
        sample1: np.ndarray,
        sample2: np.ndarray
    ) -> Dict[str, Any]:
        """
        Compare two distributions using various tests.
        
        Args:
            sample1: First sample
            sample2: Second sample
            
        Returns:
            Dictionary with various test results
        """
        results = {}
        
        # Two-sample t-test
        t_result = stats.ttest_ind(sample1, sample2)
        results['t_test'] = {
            'statistic': float(t_result.__getattribute__('statistic')),
            'p_value': float(t_result.__getattribute__('pvalue'))
        }
        
        # Mann-Whitney U test (non-parametric)
        mw_result = stats.mannwhitneyu(sample1, sample2, alternative='two-sided')
        results['mann_whitney'] = {
            'statistic': float(mw_result.__getattribute__('statistic')),
            'p_value': float(mw_result.__getattribute__('pvalue'))
        }
        
        # Kolmogorov-Smirnov test
        ks_result = stats.ks_2samp(sample1, sample2)
        results['kolmogorov_smirnov'] = {
            'statistic': float(ks_result.__getattribute__('statistic')),
            'p_value': float(ks_result.__getattribute__('pvalue'))
        }
        
        # Effect size
        cohens_d = StatisticalTests.cohens_d(sample1, sample2)
        results['cohens_d'] = {'effect_size': cohens_d}
        
        return results 