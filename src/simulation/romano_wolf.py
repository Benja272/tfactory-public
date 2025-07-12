"""
Romano-Wolf Step-Down Procedure for Multiple Hypothesis Testing

This module implements the Romano-Wolf procedure for controlling the Family-Wise
Error Rate (FWER) when testing multiple hypotheses simultaneously. It includes
both the original Romano-Wolf step-down procedure and Benjamini-Hochberg FDR
control as alternatives.

References:
- Romano, J.P. and Wolf, M. (2005). Stepwise multiple testing as formalized data snooping.
- Benjamini, Y. and Hochberg, Y. (1995). Controlling the false discovery rate.
"""

import numpy as np
import scipy.stats as stats
from typing import List, Tuple, Optional, Dict, Any, Union
from dataclasses import dataclass
import warnings
import time


@dataclass
class RomanoWolfResult:
    """Results from Romano-Wolf step-down procedure."""
    rejected_hypotheses: List[int]
    critical_values: np.ndarray
    step_down_sequence: List[Tuple[int, float, float, bool]]  # (idx, stat, critical, rejected)
    num_hypotheses: int
    alpha: float
    power_estimate: float
    computational_time: float = 0.0


@dataclass
class FDRResult:
    """Results from Benjamini-Hochberg FDR procedure."""
    rejected_hypotheses: List[int]
    adjusted_p_values: np.ndarray
    critical_values: np.ndarray
    num_hypotheses: int
    alpha: float
    fdr_level: float
    computational_time: float = 0.0


@dataclass
class MultipleTestingResult:
    """Unified results for multiple testing procedures."""
    rejected_hypotheses: List[int]
    adjusted_p_values: Optional[np.ndarray]
    critical_values: np.ndarray
    method_used: str
    num_hypotheses: int
    alpha: float
    power_analysis: Dict[str, float]
    hypothesis_descriptions: List[str]
    step_details: Optional[List[Any]]  # Step-by-step details for debugging


class RomanoWolfProcedure:
    """
    Romano-Wolf step-down procedure for FWER control.
    
    The Romano-Wolf procedure controls the Family-Wise Error Rate by using
    a step-down approach that compares each test statistic to quantiles
    of the maximum statistic distribution under the null hypothesis.
    """
    
    def __init__(self, alpha: float = 0.05, random_state: Optional[int] = None):
        """
        Initialize Romano-Wolf procedure.
        
        Args:
            alpha: Significance level (default 0.05)
            random_state: Random seed for reproducibility
        """
        self.alpha = alpha
        self.random_state = random_state
        if random_state is not None:
            np.random.seed(random_state)
    
    def stepdown_procedure(
        self, 
        test_statistics: np.ndarray,
        bootstrap_null_distributions: np.ndarray,
        alternative: str = 'two-sided'
    ) -> RomanoWolfResult:
        """
        Apply Romano-Wolf step-down procedure.
        
        Args:
            test_statistics: Observed test statistics for each hypothesis
            bootstrap_null_distributions: Bootstrap samples under null (B x S matrix)
            alternative: Type of test ('two-sided', 'greater', 'less')
            
        Returns:
            RomanoWolfResult with rejected hypotheses and step details
        """
        if len(test_statistics.shape) != 1:
            raise ValueError("test_statistics must be 1-dimensional")
        
        if bootstrap_null_distributions.shape[1] != len(test_statistics):
            raise ValueError("Bootstrap samples must match number of test statistics")
        
        S = len(test_statistics)
        B = bootstrap_null_distributions.shape[0]
        
        # Minimum bootstrap samples validation for reliable FWER control
        if B < 500:
            raise ValueError(f"Romano-Wolf procedure requires minimum 500 bootstrap samples for stable critical values, "
                           f"got {B}. Fewer samples produce unreliable Family-Wise Error Rate control.")
        
        if B < 1000:
            warnings.warn(f"Romano-Wolf procedure with {B} bootstrap samples may produce unstable critical values. "
                         f"Recommended minimum: 1000+ samples for reliable FWER control at nominal level.",
                         UserWarning, stacklevel=2)

        start_time = time.time()
        
        # Sort hypotheses by test statistic (descending for two-sided/greater)
        if alternative in ['two-sided', 'greater']:
            order = np.argsort(-np.abs(test_statistics) if alternative == 'two-sided' else -test_statistics)
            sorted_stats = (np.abs(test_statistics) if alternative == 'two-sided' 
                          else test_statistics)[order]
        else:  # 'less'
            order = np.argsort(test_statistics)
            sorted_stats = test_statistics[order]
        
        # Sort bootstrap distributions accordingly
        if alternative == 'two-sided':
            sorted_boot = np.abs(bootstrap_null_distributions)[:, order]
        elif alternative == 'greater':
            sorted_boot = bootstrap_null_distributions[:, order]
        else:  # 'less'
            sorted_boot = bootstrap_null_distributions[:, order]
        
        rejected = np.zeros(S, dtype=bool)
        step_details = []
        critical_values = np.zeros(S)
        
        # Step-down procedure
        for j in range(S):
            # For step j, compute quantile of max over remaining hypotheses
            if alternative == 'less':
                max_remaining = np.min(sorted_boot[:, j:], axis=1)
                critical_value = np.quantile(max_remaining, self.alpha)
                reject_condition = sorted_stats[j] < critical_value
            else:  # 'two-sided' or 'greater'
                max_remaining = np.max(sorted_boot[:, j:], axis=1)
                critical_value = np.quantile(max_remaining, 1 - self.alpha)
                reject_condition = sorted_stats[j] > critical_value
            
            critical_values[order[j]] = critical_value
            
            step_details.append((
                order[j],  # Original hypothesis index
                sorted_stats[j],  # Test statistic
                critical_value,  # Critical value
                reject_condition  # Whether rejected
            ))
            
            if reject_condition:
                rejected[order[j]] = True
            else:
                # Stop at first non-rejection (step-down)
                break
        
        # Estimate power (proportion of bootstrap samples exceeding critical values)
        power_estimate = self._estimate_power(
            test_statistics, bootstrap_null_distributions, critical_values, alternative
        )
        
        computation_time = time.time() - start_time
        
        return RomanoWolfResult(
            rejected_hypotheses=list(np.where(rejected)[0]),
            critical_values=critical_values,
            step_down_sequence=step_details,
            num_hypotheses=S,
            alpha=self.alpha,
            power_estimate=power_estimate,
            computational_time=computation_time
        )
    
    def _estimate_power(
        self,
        test_statistics: np.ndarray,
        bootstrap_null_distributions: np.ndarray,
        critical_values: np.ndarray,
        alternative: str
    ) -> float:
        """
        Estimate statistical power of the procedure.
        
        Args:
            test_statistics: Observed test statistics
            bootstrap_null_distributions: Bootstrap null distributions
            critical_values: Critical values from step-down procedure
            alternative: Type of test
            
        Returns:
            Estimated power (0-1)
        """
        # Simple power estimate: fraction of null samples that would be rejected
        if alternative == 'two-sided':
            rejections = np.abs(bootstrap_null_distributions) > critical_values[np.newaxis, :]
        elif alternative == 'greater':
            rejections = bootstrap_null_distributions > critical_values[np.newaxis, :]
        else:  # 'less'
            rejections = bootstrap_null_distributions < critical_values[np.newaxis, :]
        
        # Power is probability of rejecting at least one hypothesis
        any_rejection = np.any(rejections, axis=1)
        return np.mean(any_rejection)


class BenjaminiHochbergFDR:
    """
    Benjamini-Hochberg procedure for FDR control.
    
    Alternative to Romano-Wolf when more power is desired at the cost
    of controlling False Discovery Rate instead of Family-Wise Error Rate.
    """
    
    def __init__(self, alpha: float = 0.05):
        """
        Initialize Benjamini-Hochberg procedure.
        
        Args:
            alpha: Target FDR level (default 0.05)
        """
        self.alpha = alpha
    
    def fdr_procedure(self, p_values: Union[List[float], np.ndarray]) -> FDRResult:
        """
        Apply Benjamini-Hochberg FDR procedure.
        
        Args:
            p_values: P-values for each hypothesis (list or numpy array)
            
        Returns:
            FDRResult with rejected hypotheses and adjusted p-values
        """
        # Convert to numpy array if needed
        p_values = np.asarray(p_values)
        
        if len(p_values.shape) != 1:
            raise ValueError("p_values must be 1-dimensional")
        
        m = len(p_values)
        
        start_time = time.time()
        
        # Use SciPy's false_discovery_control (available in SciPy >= 1.9)
        try:
            # Try to use SciPy's implementation
            adjusted_p_values = stats.false_discovery_control(
                p_values, method='bh'
            )
            # Apply our alpha threshold
            rejected_indices = list(np.where(adjusted_p_values <= self.alpha)[0])
        except (AttributeError, TypeError):
            # Fallback to manual implementation
            rejected_indices, adjusted_p_values = self._manual_bh_procedure(p_values)
        
        # Calculate critical values
        sorted_indices = np.argsort(p_values)
        critical_values = np.zeros(m)
        
        for i, idx in enumerate(sorted_indices):
            critical_values[idx] = (i + 1) / m * self.alpha
        
        # Calculate actual FDR level
        if len(rejected_indices) > 0:
            fdr_level = float(np.mean(adjusted_p_values[rejected_indices]))
        else:
            fdr_level = 0.0
        
        computation_time = time.time() - start_time
        
        return FDRResult(
            rejected_hypotheses=rejected_indices,
            adjusted_p_values=adjusted_p_values,
            critical_values=critical_values,
            num_hypotheses=m,
            alpha=self.alpha,
            fdr_level=fdr_level,
            computational_time=computation_time
        )
    
    def _manual_bh_procedure(self, p_values: np.ndarray) -> Tuple[List[int], np.ndarray]:
        """
        Manual implementation of Benjamini-Hochberg procedure.
        
        Args:
            p_values: Array of p-values
            
        Returns:
            Tuple of (rejected_indices, adjusted_p_values)
        """
        m = len(p_values)
        
        # Sort p-values
        sorted_indices = np.argsort(p_values)
        sorted_p_values = p_values[sorted_indices]
        
        # Calculate adjusted p-values (Benjamini-Hochberg)
        adjusted_p_values = np.zeros(m)
        
        # Work backwards through sorted p-values
        adjusted_p_values[sorted_indices[-1]] = sorted_p_values[-1]
        
        for i in range(m - 2, -1, -1):
            idx = sorted_indices[i]
            raw_adjusted = sorted_p_values[i] * m / (i + 1)
            prev_adjusted = adjusted_p_values[sorted_indices[i + 1]]
            adjusted_p_values[idx] = min(raw_adjusted, prev_adjusted)
        
        # Find rejections
        rejected_indices = list(np.where(adjusted_p_values <= self.alpha)[0])
        
        return rejected_indices, adjusted_p_values


class MultipleTestingController:
    """
    Unified controller for multiple testing procedures.
    
    Provides a single interface for both Romano-Wolf FWER control
    and Benjamini-Hochberg FDR control, with automatic method selection.
    """
    
    def __init__(
        self, 
        alpha: float = 0.05, 
        method: str = 'romano_wolf',
        random_state: Optional[int] = None
    ):
        """
        Initialize multiple testing controller.
        
        Args:
            alpha: Significance level
            method: 'romano_wolf', 'fdr_bh', or 'auto'
            random_state: Random seed for reproducibility
        """
        self.alpha = alpha
        self.method = method
        self.random_state = random_state
        
        self.romano_wolf = RomanoWolfProcedure(alpha, random_state)
        self.fdr_bh = BenjaminiHochbergFDR(alpha)
    
    def control_error_rate(
        self,
        test_statistics: Optional[np.ndarray] = None,
        p_values: Optional[np.ndarray] = None,
        bootstrap_null_distributions: Optional[np.ndarray] = None,
        hypothesis_descriptions: Optional[List[str]] = None,
        alternative: str = 'two-sided',
        auto_method_threshold: int = 10
    ) -> MultipleTestingResult:
        """
        Apply multiple testing correction.
        
        Args:
            test_statistics: Test statistics (required for Romano-Wolf)
            p_values: P-values (required for FDR, optional for Romano-Wolf)
            bootstrap_null_distributions: Bootstrap samples (required for Romano-Wolf)
            hypothesis_descriptions: Human-readable descriptions
            alternative: Type of test ('two-sided', 'greater', 'less')
            auto_method_threshold: Switch to FDR for > this many hypotheses
            
        Returns:
            MultipleTestingResult with correction results
        """
        # Input validation
        if test_statistics is None and p_values is None:
            raise ValueError("Either test_statistics or p_values must be provided")
        
        # Determine number of hypotheses
        if test_statistics is not None:
            num_hypotheses = len(test_statistics)
        elif p_values is not None:
            num_hypotheses = len(p_values)
        else:
            raise ValueError("At least one of test_statistics or p_values must be provided")
        
        # Minimum hypotheses validation for meaningful multiple testing
        if num_hypotheses < 2:
            raise ValueError(f"Multiple testing requires minimum 2 hypotheses, got {num_hypotheses}. "
                           f"Single hypothesis testing does not require multiple testing correction.")
        
        # Auto method selection
        if self.method == 'auto':
            selected_method = 'fdr_bh' if num_hypotheses > auto_method_threshold else 'romano_wolf'
        else:
            selected_method = self.method
        
        # Generate default descriptions
        if hypothesis_descriptions is None:
            hypothesis_descriptions = [f"Hypothesis {i+1}" for i in range(num_hypotheses)]
        
        # Apply selected method
        if selected_method == 'romano_wolf':
            if test_statistics is None or bootstrap_null_distributions is None:
                raise ValueError("Romano-Wolf requires test_statistics and bootstrap_null_distributions")
            
            rw_result = self.romano_wolf.stepdown_procedure(
                test_statistics, bootstrap_null_distributions, alternative
            )
            
            return MultipleTestingResult(
                rejected_hypotheses=rw_result.rejected_hypotheses,
                adjusted_p_values=None,
                critical_values=rw_result.critical_values,
                method_used='romano_wolf',
                num_hypotheses=rw_result.num_hypotheses,
                alpha=self.alpha,
                power_analysis={'estimated_power': rw_result.power_estimate},
                hypothesis_descriptions=hypothesis_descriptions,
                step_details=rw_result.step_down_sequence
            )
        
        elif selected_method == 'fdr_bh':
            if p_values is None:
                # Convert test statistics to p-values using bootstrap if available
                if bootstrap_null_distributions is not None and test_statistics is not None:
                    p_values = self._test_statistics_to_pvalues(
                        test_statistics, bootstrap_null_distributions, alternative
                    )
                else:
                    raise ValueError("FDR requires p_values or bootstrap_null_distributions for conversion")
            
            fdr_result = self.fdr_bh.fdr_procedure(p_values)
            
            return MultipleTestingResult(
                rejected_hypotheses=fdr_result.rejected_hypotheses,
                adjusted_p_values=fdr_result.adjusted_p_values,
                critical_values=fdr_result.critical_values,
                method_used='fdr_bh',
                num_hypotheses=fdr_result.num_hypotheses,
                alpha=self.alpha,
                power_analysis={'fdr_level': fdr_result.fdr_level},
                hypothesis_descriptions=hypothesis_descriptions,
                step_details=None
            )
        
        else:
            raise ValueError(f"Unknown method: {selected_method}")
    
    def _test_statistics_to_pvalues(
        self,
        test_statistics: np.ndarray,
        bootstrap_null_distributions: np.ndarray,
        alternative: str
    ) -> np.ndarray:
        """Convert test statistics to p-values using bootstrap distributions."""
        p_values = np.zeros(len(test_statistics))
        
        for i, stat in enumerate(test_statistics):
            null_dist = bootstrap_null_distributions[:, i]
            
            if alternative == 'two-sided':
                p_values[i] = 2 * min(
                    np.mean(null_dist >= np.abs(stat)),
                    np.mean(null_dist <= -np.abs(stat))
                )
            elif alternative == 'greater':
                p_values[i] = np.mean(null_dist >= stat)
            else:  # 'less'
                p_values[i] = np.mean(null_dist <= stat)
            
            # Ensure p-values are in [0, 1]
            p_values[i] = np.clip(p_values[i], 0.0, 1.0)
        
        return p_values 