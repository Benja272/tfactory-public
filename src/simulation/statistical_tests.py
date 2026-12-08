"""
Statistical tests for bootstrap analysis.

This module provides common statistical tests used in bootstrap analysis,
including t-tests, effect size calculations, and power analysis.
"""

import warnings
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import scipy.stats as stats
import statsmodels.stats.power as smp


@dataclass(frozen=True)
class TTestResult:
    """One-sample t-test outcome."""

    t_statistic: float
    p_value: float
    degrees_of_freedom: int
    sample_mean: float
    sample_std: float
    null_mean: float


@dataclass(frozen=True)
class PowerAnalysisResult:
    """Power or required-sample-size analysis; exactly the fields of the requested mode are set.

    - power given a one-sample size: `power`, `sample_size`
    - required one-sample size: `required_sample_size`, `power` (the requested power)
    - power given a two-sample size: `power`, `sample_size_per_group`
    - required two-sample size: `required_sample_size_per_group`, `total_sample_size`, `power`
    """

    effect_size: float
    alpha: float
    power: float
    sample_size: Optional[int]
    required_sample_size: Optional[int]
    sample_size_per_group: Optional[int]
    required_sample_size_per_group: Optional[int]
    total_sample_size: Optional[int]


@dataclass(frozen=True)
class StatisticPValue:
    """A test statistic and its p-value."""

    statistic: float
    p_value: float


@dataclass(frozen=True)
class AndersonDarlingResult:
    """Anderson-Darling normality test: statistic against tabulated critical values."""

    statistic: float
    critical_values: List[float]
    significance_levels: List[float]


@dataclass(frozen=True)
class NormalityTestResult:
    """Normality tests; a field is None when the sample size is outside that test's range."""

    shapiro_wilk: Optional[StatisticPValue]  # n <= 5000
    anderson_darling: AndersonDarlingResult
    jarque_bera: Optional[StatisticPValue]  # n >= 20


@dataclass(frozen=True)
class DistributionComparison:
    """Parametric, rank-based and distributional two-sample tests plus the effect size."""

    t_test: StatisticPValue
    mann_whitney: StatisticPValue
    kolmogorov_smirnov: StatisticPValue
    cohens_d: float


class StatisticalTests:
    """Common statistical tests for bootstrap analysis."""

    @staticmethod
    def one_sample_ttest(sample: np.ndarray, null_mean: float = 0.0, alternative: str = "two-sided") -> TTestResult:
        """
        Perform one-sample t-test using scipy.

        Args:
            sample: Sample data
            null_mean: Null hypothesis mean
            alternative: 'two-sided', 'greater', or 'less'

        Returns:
            TTestResult with t-statistic, p-value, degrees of freedom
        """
        if len(sample) == 0:
            raise ValueError("Sample cannot be empty")

        # Minimum sample size validation for reliable t-test
        if len(sample) < 5:
            raise ValueError(
                f"One-sample t-test requires minimum 5 observations for basic statistical validity, "
                f"got {len(sample)}. T-distribution assumptions invalid with fewer observations."
            )

        if len(sample) < 20:
            warnings.warn(
                f"One-sample t-test with {len(sample)} observations may produce unreliable results. "
                f"T-distribution approximation improves with larger samples (recommended minimum: 20).",
                UserWarning,
                stacklevel=2,
            )

        # Use scipy's ttest_1samp directly
        result = stats.ttest_1samp(sample, null_mean, alternative=alternative)
        return TTestResult(
            t_statistic=float(result.__getattribute__("statistic")),
            p_value=float(result.__getattribute__("pvalue")),
            degrees_of_freedom=len(sample) - 1,
            sample_mean=float(np.mean(sample)),
            sample_std=float(np.std(sample, ddof=1)),
            null_mean=null_mean,
        )

    @staticmethod
    def cohens_d(sample1: np.ndarray, sample2: Optional[np.ndarray] = None, null_mean: float = 0.0) -> float:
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
                warnings.warn(
                    f"Cohen's d calculation with {len(sample1)} observations may be unstable. "
                    f"Effect size estimates stabilize with larger samples (recommended minimum: 25).",
                    UserWarning,
                    stacklevel=2,
                )

            mean_diff = np.mean(sample1) - null_mean
            std = np.std(sample1, ddof=1)

            if std == 0:
                return 0.0

            return float(mean_diff / std)
        else:
            # Two-sample effect size
            if len(sample1) < 25 or len(sample2) < 25:
                warnings.warn(
                    f"Cohen's d calculation with samples of size {len(sample1)}, {len(sample2)} may be unstable. "
                    f"Effect size estimates improve with larger samples (recommended minimum: 25 per group).",
                    UserWarning,
                    stacklevel=2,
                )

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
        test_type: str = "one_sample",
    ) -> PowerAnalysisResult:
        """
        Estimate statistical power or required sample size using statsmodels.

        Args:
            effect_size: Cohen's d effect size
            alpha: Significance level
            sample_size: Sample size (if calculating power)
            power: Desired power (if calculating sample size)
            test_type: 'one_sample' or 'two_sample'

        Returns:
            PowerAnalysisResult (only the fields of the requested mode are set)
        """
        if sample_size is None and power is None:
            raise ValueError("Either sample_size or power must be specified")

        if test_type == "one_sample":
            if sample_size is not None:
                # Calculate power given sample size
                calculated_power = smp.ttest_power(effect_size, sample_size, alpha, alternative="two-sided")
                return PowerAnalysisResult(
                    effect_size=effect_size,
                    alpha=alpha,
                    power=float(calculated_power),
                    sample_size=sample_size,
                    required_sample_size=None,
                    sample_size_per_group=None,
                    required_sample_size_per_group=None,
                    total_sample_size=None,
                )
            else:
                # Calculate required sample size given power
                required_n = smp.tt_solve_power(
                    effect_size=effect_size, alpha=alpha, power=power, alternative="two-sided"
                )
                return PowerAnalysisResult(
                    effect_size=effect_size,
                    alpha=alpha,
                    power=float(power) if power is not None else 0.0,
                    sample_size=None,
                    required_sample_size=int(np.ceil(required_n)),
                    sample_size_per_group=None,
                    required_sample_size_per_group=None,
                    total_sample_size=None,
                )

        elif test_type == "two_sample":
            if sample_size is not None:
                # Calculate power for two-sample test
                calculated_power = smp.ttest_power(effect_size, sample_size / 2, alpha, alternative="two-sided")
                return PowerAnalysisResult(
                    effect_size=effect_size,
                    alpha=alpha,
                    power=float(calculated_power),
                    sample_size=None,
                    required_sample_size=None,
                    sample_size_per_group=sample_size // 2,
                    required_sample_size_per_group=None,
                    total_sample_size=None,
                )
            else:
                # Calculate required sample size for two-sample test
                required_n_per_group = smp.tt_solve_power(
                    effect_size=effect_size, alpha=alpha, power=power, alternative="two-sided"
                )
                return PowerAnalysisResult(
                    effect_size=effect_size,
                    alpha=alpha,
                    power=float(power) if power is not None else 0.0,
                    sample_size=None,
                    required_sample_size=None,
                    sample_size_per_group=None,
                    required_sample_size_per_group=int(np.ceil(required_n_per_group)),
                    total_sample_size=int(np.ceil(required_n_per_group)) * 2,
                )

        else:
            raise ValueError("test_type must be 'one_sample' or 'two_sample'")

    @staticmethod
    def confidence_interval(sample: np.ndarray, confidence: float = 0.95) -> Tuple[float, float]:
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
    def normality_test(sample: np.ndarray) -> NormalityTestResult:
        """
        Test for normality using multiple methods.

        Args:
            sample: Sample data

        Returns:
            NormalityTestResult with each applicable test's statistic and p-value
        """
        if len(sample) < 8:
            raise ValueError(
                f"Normality tests require minimum 8 observations for basic statistical validity, "
                f"got {len(sample)}. Test statistics unreliable with smaller samples."
            )

        if len(sample) < 3:
            raise ValueError("Sample size must be at least 3 for normality tests")

        shapiro_wilk: Optional[StatisticPValue] = None
        jarque_bera: Optional[StatisticPValue] = None

        # Shapiro-Wilk test (good for small samples)
        if len(sample) <= 5000:
            shapiro_stat, shapiro_p = stats.shapiro(sample)
            shapiro_wilk = StatisticPValue(statistic=float(shapiro_stat), p_value=float(shapiro_p))

        # Anderson-Darling test
        anderson_result = stats.anderson(sample, dist="norm")
        anderson_darling = AndersonDarlingResult(
            statistic=float(anderson_result.__getattribute__("statistic")),
            critical_values=anderson_result.__getattribute__("critical_values").tolist(),
            significance_levels=anderson_result.__getattribute__("significance_level").tolist(),
        )

        # Jarque-Bera test (good for large samples)
        if len(sample) >= 20:
            jb_result = stats.jarque_bera(sample)
            jarque_bera = StatisticPValue(
                statistic=float(jb_result.__getattribute__("statistic")),
                p_value=float(jb_result.__getattribute__("pvalue")),
            )

        return NormalityTestResult(
            shapiro_wilk=shapiro_wilk, anderson_darling=anderson_darling, jarque_bera=jarque_bera
        )

    @staticmethod
    def compare_distributions(sample1: np.ndarray, sample2: np.ndarray) -> DistributionComparison:
        """
        Compare two distributions using various tests.

        Args:
            sample1: First sample
            sample2: Second sample

        Returns:
            DistributionComparison with the t, Mann-Whitney and Kolmogorov-Smirnov tests and Cohen's d
        """
        # Two-sample t-test
        t_result = stats.ttest_ind(sample1, sample2)

        # Mann-Whitney U test (non-parametric)
        mw_result = stats.mannwhitneyu(sample1, sample2, alternative="two-sided")

        # Kolmogorov-Smirnov test
        ks_result = stats.ks_2samp(sample1, sample2)

        return DistributionComparison(
            t_test=StatisticPValue(
                statistic=float(t_result.__getattribute__("statistic")),
                p_value=float(t_result.__getattribute__("pvalue")),
            ),
            mann_whitney=StatisticPValue(
                statistic=float(mw_result.__getattribute__("statistic")),
                p_value=float(mw_result.__getattribute__("pvalue")),
            ),
            kolmogorov_smirnov=StatisticPValue(
                statistic=float(ks_result.__getattribute__("statistic")),
                p_value=float(ks_result.__getattribute__("pvalue")),
            ),
            cohens_d=StatisticalTests.cohens_d(sample1, sample2),
        )
