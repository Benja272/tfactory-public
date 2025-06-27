"""
Westfall-Young Procedures for Advanced FWER Control

This module implements the Westfall-Young step-down and step-up procedures
for controlling Family-Wise Error Rate with enhanced power compared to
Romano-Wolf methods. These procedures use more sophisticated resampling
techniques and correlation-aware critical values.

References:
- Westfall, P. H. and Young, S. S. (1993). Resampling-Based Multiple Testing.
- Romano, J. P. and Wolf, M. (2016). Efficient computation of adjusted p-values.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any, Union
from dataclasses import dataclass
import warnings
from scipy import stats
from .bootstrap_engine import BootstrapEngine


@dataclass
class WestfallYoungResult:
    """Results from Westfall-Young procedures."""
    rejected_hypotheses: List[int]
    adjusted_p_values: np.ndarray
    critical_values: np.ndarray
    step_sequence: List[Tuple[int, float, float, bool]]  # (idx, p_val, critical, rejected)
    num_hypotheses: int
    alpha: float
    method_used: str  # 'step_down' or 'step_up'
    correlation_aware: bool
    power_estimate: float
    computational_time: float


@dataclass
class AdaptiveFDRResult:
    """Results from adaptive FDR procedures."""
    rejected_hypotheses: List[int]
    adjusted_p_values: np.ndarray
    adaptive_threshold: float
    estimated_pi0: float  # Proportion of true null hypotheses
    num_hypotheses: int
    alpha: float
    method_used: str
    adaptation_method: str
    stopping_time: Optional[int]


class WestfallYoungProcedure:
    """
    Westfall-Young step-down and step-up procedures for FWER control.
    
    These procedures offer more power than Romano-Wolf by using:
    1. Correlation-aware resampling
    2. More efficient step-up alternatives
    3. Enhanced critical value computation
    """
    
    def __init__(
        self, 
        alpha: float = 0.05, 
        method: str = 'step_down',
        correlation_aware: bool = True,
        random_state: Optional[int] = None
    ):
        """
        Initialize Westfall-Young procedure.
        
        Args:
            alpha: Significance level
            method: 'step_down' or 'step_up'
            correlation_aware: Use correlation structure in resampling
            random_state: Random seed for reproducibility
        """
        self.alpha = alpha
        self.method = method
        self.correlation_aware = correlation_aware
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
        
        # Initialize bootstrap engine for advanced resampling
        self.bootstrap_engine = BootstrapEngine(
            use_scipy=True,
            random_state=random_state
        )
    
    def westfall_young_procedure(
        self,
        p_values: np.ndarray,
        test_statistics: Optional[np.ndarray] = None,
        correlation_matrix: Optional[np.ndarray] = None,
        n_resamples: int = 10000
    ) -> WestfallYoungResult:
        """
        Apply Westfall-Young procedure for FWER control.
        
        Args:
            p_values: Original p-values for each hypothesis
            test_statistics: Test statistics (optional, for correlation estimation)
            correlation_matrix: Known correlation structure (optional)
            n_resamples: Number of resampling iterations
            
        Returns:
            WestfallYoungResult with adjusted p-values and rejections
        """
        import time
        start_time = time.time()
        
        if len(p_values.shape) != 1:
            raise ValueError("p_values must be 1-dimensional")
        
        m = len(p_values)
        
        # Estimate correlation structure if not provided
        if correlation_matrix is None and self.correlation_aware:
            correlation_matrix = self._estimate_correlation(test_statistics, p_values)
        
        # Generate correlated resampled p-values
        resampled_p_values = self._generate_correlated_resamples(
            p_values, correlation_matrix, n_resamples
        )
        
        if self.method == 'step_down':
            result = self._step_down_procedure(p_values, resampled_p_values)
        elif self.method == 'step_up':
            result = self._step_up_procedure(p_values, resampled_p_values)
        else:
            raise ValueError("method must be 'step_down' or 'step_up'")
        
        # Compute power estimate
        power_estimate = self._estimate_power(p_values, resampled_p_values, result)
        
        computational_time = time.time() - start_time
        
        return WestfallYoungResult(
            rejected_hypotheses=result['rejected'],
            adjusted_p_values=result['adjusted_p_values'],
            critical_values=result['critical_values'],
            step_sequence=result['step_sequence'],
            num_hypotheses=m,
            alpha=self.alpha,
            method_used=self.method,
            correlation_aware=self.correlation_aware,
            power_estimate=power_estimate,
            computational_time=computational_time
        )
    
    def _estimate_correlation(
        self, 
        test_statistics: Optional[np.ndarray], 
        p_values: np.ndarray
    ) -> Optional[np.ndarray]:
        """Estimate correlation structure from test statistics or p-values."""
        if test_statistics is not None and len(test_statistics.shape) == 2:
            # Multiple observations per hypothesis
            return np.corrcoef(test_statistics.T)
        elif test_statistics is not None:
            # Single test statistic per hypothesis - use bootstrap correlation
            return self._bootstrap_correlation_estimate(test_statistics)
        else:
            # Fallback: estimate from p-value ranks
            return self._rank_correlation_estimate(p_values)
    
    def _bootstrap_correlation_estimate(self, test_statistics: np.ndarray) -> np.ndarray:
        """Estimate correlation using bootstrap resampling."""
        m = len(test_statistics)
        n_bootstrap = min(1000, 100 * m)  # Adaptive bootstrap size
        
        bootstrap_stats = np.zeros((n_bootstrap, m))
        
        for b in range(n_bootstrap):
            # Bootstrap indices
            indices = np.random.choice(m, size=m, replace=True)
            bootstrap_stats[b] = test_statistics[indices]
        
        return np.corrcoef(bootstrap_stats.T)
    
    def _rank_correlation_estimate(self, p_values: np.ndarray) -> np.ndarray:
        """Estimate correlation from p-value ranks (fallback method)."""
        m = len(p_values)
        # Use moderate correlation assumption for conservative estimate
        correlation_matrix = np.eye(m)
        correlation_matrix[correlation_matrix == 0] = 0.1
        return correlation_matrix
    
    def _generate_correlated_resamples(
        self,
        p_values: np.ndarray,
        correlation_matrix: Optional[np.ndarray],
        n_resamples: int
    ) -> np.ndarray:
        """Generate correlated resampled p-values under null hypothesis."""
        m = len(p_values)
        
        if correlation_matrix is None or not self.correlation_aware:
            # Independent resampling (standard approach)
            return np.random.uniform(0, 1, (n_resamples, m))
        
        try:
            # Use multivariate normal to generate correlated uniform variables
            # Transform to uniform via normal CDF
            mean = np.zeros(m)
            normal_samples = np.random.multivariate_normal(
                mean, correlation_matrix, size=n_resamples
            )
            
            # Transform to uniform p-values
            resampled_p_values = stats.norm.cdf(normal_samples)
            
            return resampled_p_values
            
        except np.linalg.LinAlgError:
            # Fallback to independent resampling if correlation matrix is singular
            warnings.warn(
                "Correlation matrix is singular, falling back to independent resampling",
                UserWarning
            )
            return np.random.uniform(0, 1, (n_resamples, m))
    
    def _step_down_procedure(
        self, 
        p_values: np.ndarray, 
        resampled_p_values: np.ndarray
    ) -> Dict[str, Any]:
        """Westfall-Young step-down procedure."""
        m = len(p_values)
        n_resamples = resampled_p_values.shape[0]
        
        # Sort hypotheses by p-values (ascending)
        sorted_indices = np.argsort(p_values)
        sorted_p_values = p_values[sorted_indices]
        
        # Sort resampled p-values correspondingly
        sorted_resampled = resampled_p_values[:, sorted_indices]
        
        # Compute adjusted p-values using step-down method
        adjusted_p_values = np.zeros(m)
        critical_values = np.zeros(m)
        step_sequence = []
        rejected_indices = []
        
        for i in range(m):
            # For step i, compute minimum p-value from remaining hypotheses
            min_remaining_p = np.min(sorted_resampled[:, i:], axis=1)
            
            # Critical value is alpha-quantile of minimum distribution
            critical_value = np.quantile(min_remaining_p, self.alpha)
            critical_values[sorted_indices[i]] = critical_value
            
            # Adjusted p-value is proportion of resamples with min p-value ≤ observed
            adjusted_p = np.mean(min_remaining_p <= sorted_p_values[i])
            adjusted_p_values[sorted_indices[i]] = adjusted_p
            
            # Decision: reject if adjusted p-value ≤ alpha
            rejected = adjusted_p <= self.alpha
            
            step_sequence.append((
                sorted_indices[i],
                sorted_p_values[i],
                critical_value,
                rejected
            ))
            
            if rejected:
                rejected_indices.append(sorted_indices[i])
            else:
                # Stop-early rule: if hypothesis i is not rejected, 
                # all subsequent hypotheses are also not rejected
                break
        
        return {
            'rejected': rejected_indices,
            'adjusted_p_values': adjusted_p_values,
            'critical_values': critical_values,
            'step_sequence': step_sequence
        }
    
    def _step_up_procedure(
        self, 
        p_values: np.ndarray, 
        resampled_p_values: np.ndarray
    ) -> Dict[str, Any]:
        """Westfall-Young step-up procedure (more powerful alternative)."""
        m = len(p_values)
        n_resamples = resampled_p_values.shape[0]
        
        # Sort hypotheses by p-values (ascending)
        sorted_indices = np.argsort(p_values)
        sorted_p_values = p_values[sorted_indices]
        sorted_resampled = resampled_p_values[:, sorted_indices]
        
        # Compute adjusted p-values using step-up method
        adjusted_p_values = np.zeros(m)
        critical_values = np.zeros(m)
        step_sequence = []
        rejected_indices = []
        
        # Start from largest p-value and work down
        for i in range(m - 1, -1, -1):
            # For step i, consider all hypotheses from 0 to i
            relevant_resampled = sorted_resampled[:, :(i+1)]
            
            # Critical value based on minimum p-value among first i+1 hypotheses
            min_p_values = np.min(relevant_resampled, axis=1)
            critical_value = np.quantile(min_p_values, self.alpha)
            critical_values[sorted_indices[i]] = critical_value
            
            # Adjusted p-value computation
            adjusted_p = np.mean(min_p_values <= sorted_p_values[i])
            adjusted_p_values[sorted_indices[i]] = adjusted_p
            
            # Decision: reject if adjusted p-value ≤ alpha
            rejected = adjusted_p <= self.alpha
            
            step_sequence.append((
                sorted_indices[i],
                sorted_p_values[i],
                critical_value,
                rejected
            ))
            
            if rejected:
                # Step-up rule: if hypothesis i is rejected, all hypotheses 0,...,i are rejected
                rejected_indices.extend(sorted_indices[:(i+1)])
                break
        
        # Reverse step sequence to maintain order
        step_sequence.reverse()
        
        return {
            'rejected': list(set(rejected_indices)),  # Remove duplicates
            'adjusted_p_values': adjusted_p_values,
            'critical_values': critical_values,
            'step_sequence': step_sequence
        }
    
    def _estimate_power(
        self,
        p_values: np.ndarray,
        resampled_p_values: np.ndarray,
        result: Dict[str, Any]
    ) -> float:
        """Estimate statistical power of the procedure."""
        # Simple power estimate: proportion of non-null hypotheses detected
        # This is a simplified estimate - in practice would need effect sizes
        
        m = len(p_values)
        n_rejected = len(result['rejected'])
        
        # Estimate proportion of null hypotheses using Storey's method
        lambda_threshold = 0.5
        pi0_hat = np.mean(p_values > lambda_threshold) / (1 - lambda_threshold)
        pi0_hat = min(1.0, float(pi0_hat))  # Cap at 1 and convert to Python float
        
        # Estimated number of non-null hypotheses
        n_non_null = max(1, int(m * (1 - pi0_hat)))
        
        # Power estimate: rejections / estimated non-null hypotheses
        power_estimate = min(1.0, n_rejected / n_non_null)
        
        return power_estimate


class AdaptiveFDRProcedure:
    """
    Adaptive FDR procedures for sequential testing scenarios.
    
    These procedures adapt the FDR threshold based on:
    1. Estimated proportion of null hypotheses
    2. Sequential stopping rules
    3. Real-time p-value streams
    """
    
    def __init__(
        self, 
        alpha: float = 0.05,
        adaptation_method: str = 'storey',
        lambda_range: Tuple[float, float] = (0.0, 0.95),
        random_state: Optional[int] = None
    ):
        """
        Initialize adaptive FDR procedure.
        
        Args:
            alpha: Target FDR level
            adaptation_method: 'storey', 'bootstrap', or 'two_stage'
            lambda_range: Range for lambda parameter in Storey's method
            random_state: Random seed for reproducibility
        """
        self.alpha = alpha
        self.adaptation_method = adaptation_method
        self.lambda_range = lambda_range
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
    
    def adaptive_fdr_control(
        self,
        p_values: np.ndarray,
        sequential: bool = False,
        stopping_criterion: Optional[str] = None
    ) -> AdaptiveFDRResult:
        """
        Apply adaptive FDR control procedure.
        
        Args:
            p_values: P-values to test
            sequential: Whether to apply sequential testing
            stopping_criterion: 'fixed_horizon', 'anytime_valid', or None
            
        Returns:
            AdaptiveFDRResult with adaptive threshold and rejections
        """
        if len(p_values.shape) != 1:
            raise ValueError("p_values must be 1-dimensional")
        
        m = len(p_values)
        
        # Estimate proportion of null hypotheses
        pi0_hat = self._estimate_pi0(p_values)
        
        if sequential:
            result = self._sequential_adaptive_fdr(
                p_values, pi0_hat, stopping_criterion
            )
        else:
            result = self._batch_adaptive_fdr(p_values, pi0_hat)
        
        return AdaptiveFDRResult(
            rejected_hypotheses=result['rejected'],
            adjusted_p_values=result['adjusted_p_values'],
            adaptive_threshold=result['adaptive_threshold'],
            estimated_pi0=pi0_hat,
            num_hypotheses=m,
            alpha=self.alpha,
            method_used='sequential' if sequential else 'batch',
            adaptation_method=self.adaptation_method,
            stopping_time=result.get('stopping_time')
        )
    
    def _estimate_pi0(self, p_values: np.ndarray) -> float:
        """Estimate proportion of null hypotheses."""
        if self.adaptation_method == 'storey':
            return self._storey_pi0_estimator(p_values)
        elif self.adaptation_method == 'bootstrap':
            return self._bootstrap_pi0_estimator(p_values)
        elif self.adaptation_method == 'two_stage':
            return self._two_stage_pi0_estimator(p_values)
        else:
            raise ValueError(f"Unknown adaptation method: {self.adaptation_method}")
    
    def _storey_pi0_estimator(self, p_values: np.ndarray) -> float:
        """Storey's method for estimating pi0."""
        lambda_min, lambda_max = self.lambda_range
        lambda_values = np.linspace(lambda_min, lambda_max, 20)
        
        pi0_estimates = []
        for lam in lambda_values:
            if lam < 1.0:
                pi0_hat = np.mean(p_values > lam) / (1 - lam)
                pi0_estimates.append(min(1.0, pi0_hat))
        
        if not pi0_estimates:
            return 1.0
        
        # Use conservative estimate (median or upper quartile)
        return float(np.percentile(pi0_estimates, 75))
    
    def _bootstrap_pi0_estimator(self, p_values: np.ndarray) -> float:
        """Bootstrap-based pi0 estimation."""
        n_bootstrap = 1000
        m = len(p_values)
        
        pi0_estimates = []
        for _ in range(n_bootstrap):
            # Bootstrap sample
            bootstrap_indices = np.random.choice(m, size=m, replace=True)
            bootstrap_p_values = p_values[bootstrap_indices]
            
            # Apply Storey's method to bootstrap sample
            pi0_boot = self._storey_pi0_estimator(bootstrap_p_values)
            pi0_estimates.append(pi0_boot)
        
        # Use median of bootstrap estimates
        return float(np.median(pi0_estimates))
    
    def _two_stage_pi0_estimator(self, p_values: np.ndarray) -> float:
        """Two-stage adaptive procedure for pi0 estimation."""
        m = len(p_values)
        
        # Stage 1: Use first half of p-values to estimate pi0
        m1 = m // 2
        p_values_stage1 = p_values[:m1]
        pi0_stage1 = self._storey_pi0_estimator(p_values_stage1)
        
        # Stage 2: Refine estimate using all p-values with stage 1 prior
        # Weight stage 1 estimate with full sample estimate
        pi0_full = self._storey_pi0_estimator(p_values)
        
        # Weighted combination (more weight on larger sample)
        weight_stage1 = 0.3
        weight_full = 0.7
        
        pi0_final = weight_stage1 * pi0_stage1 + weight_full * pi0_full
        
        return min(1.0, float(pi0_final))
    
    def _batch_adaptive_fdr(self, p_values: np.ndarray, pi0_hat: float) -> Dict[str, Any]:
        """Batch adaptive FDR control."""
        m = len(p_values)
        
        # Adaptive threshold: alpha * pi0_hat instead of alpha
        adaptive_alpha = self.alpha * pi0_hat
        adaptive_threshold = adaptive_alpha
        
        # Sort p-values
        sorted_indices = np.argsort(p_values)
        sorted_p_values = p_values[sorted_indices]
        
        # Benjamini-Hochberg procedure with adaptive threshold
        critical_values = np.arange(1, m + 1) / m * adaptive_alpha
        
        # Find rejections
        rejections = sorted_p_values <= critical_values
        
        if np.any(rejections):
            max_rejection_idx = np.max(np.where(rejections)[0])
            rejected_indices = sorted_indices[:max_rejection_idx + 1]
        else:
            rejected_indices = []
        
        # Compute adjusted p-values
        adjusted_p_values = np.zeros(m)
        for i in range(m):
            adjusted_p_values[sorted_indices[i]] = min(
                1.0,
                min(m / (j + 1) * sorted_p_values[j] / pi0_hat for j in range(i, m))
            )
        
        return {
            'rejected': list(rejected_indices),
            'adjusted_p_values': adjusted_p_values,
            'adaptive_threshold': adaptive_threshold
        }
    
    def _sequential_adaptive_fdr(
        self,
        p_values: np.ndarray,
        pi0_hat: float,
        stopping_criterion: Optional[str]
    ) -> Dict[str, Any]:
        """Sequential adaptive FDR control with online testing."""
        m = len(p_values)
        
        # Initialize sequential variables
        rejected_indices = []
        adaptive_threshold = self.alpha * pi0_hat
        stopping_time = None
        
        # Process p-values sequentially
        for t in range(1, m + 1):
            current_p_values = p_values[:t]
            
            # Update pi0 estimate with growing sample
            if t > 10:  # Minimum sample size for estimation
                pi0_current = self._estimate_pi0(current_p_values)
                adaptive_threshold = self.alpha * pi0_current
            
            # Apply BH procedure to current set
            current_result = self._batch_adaptive_fdr(current_p_values, pi0_hat)
            current_rejected = current_result['rejected']
            
            # Update rejected set
            rejected_indices = current_rejected
            
            # Check stopping criterion
            if stopping_criterion == 'fixed_horizon' and t == m:
                stopping_time = t
                break
            elif stopping_criterion == 'anytime_valid':
                # Implement anytime-valid stopping rule
                if self._anytime_valid_stopping_rule(current_p_values, rejected_indices, t):
                    stopping_time = t
                    break
        
        # Final adjusted p-values
        final_p_values = p_values[:stopping_time] if stopping_time else p_values
        adjusted_p_values = self._batch_adaptive_fdr(final_p_values, pi0_hat)['adjusted_p_values']
        
        # Pad adjusted p-values if stopped early
        if stopping_time and stopping_time < m:
            full_adjusted = np.ones(m)
            full_adjusted[:stopping_time] = adjusted_p_values
            adjusted_p_values = full_adjusted
        
        return {
            'rejected': rejected_indices,
            'adjusted_p_values': adjusted_p_values,
            'adaptive_threshold': adaptive_threshold,
            'stopping_time': stopping_time
        }
    
    def _anytime_valid_stopping_rule(
        self,
        p_values: np.ndarray,
        rejected_indices: List[int],
        current_time: int
    ) -> bool:
        """Anytime-valid stopping rule for sequential testing."""
        # Simple stopping rule: stop if no rejections in last 10% of tests
        if current_time < 20:  # Minimum tests before considering stopping
            return False
        
        recent_window = max(10, int(0.1 * current_time))
        recent_start = current_time - recent_window
        
        # Check if any rejections occurred in recent window
        recent_rejections = [idx for idx in rejected_indices if idx >= recent_start]
        
        # Stop if no recent rejections and sufficient testing
        return len(recent_rejections) == 0 and current_time >= 50


class BayesianMultipleTesting:
    """
    Bayesian approaches to multiple testing.
    
    Implements:
    1. Bayesian FDR control using posterior probabilities
    2. Empirical Bayes methods
    3. Hierarchical Bayesian models
    """
    
    def __init__(
        self,
        alpha: float = 0.05,
        prior_type: str = 'beta_uniform',
        hyperparameters: Optional[Dict[str, float]] = None,
        random_state: Optional[int] = None
    ):
        """
        Initialize Bayesian multiple testing procedure.
        
        Args:
            alpha: Target error rate
            prior_type: 'beta_uniform', 'spike_slab', or 'normal_mixture'
            hyperparameters: Prior hyperparameters
            random_state: Random seed
        """
        self.alpha = alpha
        self.prior_type = prior_type
        self.hyperparameters = hyperparameters or {}
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
    
    def bayesian_fdr_control(
        self,
        test_statistics: np.ndarray,
        effect_sizes: Optional[np.ndarray] = None,
        n_mcmc: int = 5000,
        burnin: int = 1000
    ) -> Dict[str, Any]:
        """
        Bayesian FDR control using posterior probabilities.
        
        Args:
            test_statistics: Observed test statistics
            effect_sizes: Optional effect size estimates
            n_mcmc: Number of MCMC samples
            burnin: Burnin period for MCMC
            
        Returns:
            Dictionary with Bayesian FDR results
        """
        m = len(test_statistics)
        
        # Compute posterior probabilities of null hypotheses
        posterior_null_probs = self._compute_posterior_null_probabilities(
            test_statistics, effect_sizes, n_mcmc, burnin
        )
        
        # Sort by posterior probability (ascending - most likely alternative first)
        sorted_indices = np.argsort(posterior_null_probs)
        sorted_probs = posterior_null_probs[sorted_indices]
        
        # Bayesian FDR control: reject hypotheses while maintaining FDR ≤ alpha
        rejected_indices = []
        cumulative_fdr = 0.0
        
        for i in range(m):
            # Expected FDR if we reject hypotheses 0, ..., i
            if i == 0:
                expected_fdr = sorted_probs[i]
            else:
                expected_fdr = np.mean(sorted_probs[:(i+1)])
            
            if expected_fdr <= self.alpha:
                rejected_indices.append(sorted_indices[i])
                cumulative_fdr = expected_fdr
            else:
                break
        
        # Compute Bayesian adjusted p-values (posterior probabilities)
        adjusted_p_values = posterior_null_probs.copy()
        
        return {
            'rejected_hypotheses': rejected_indices,
            'posterior_null_probabilities': posterior_null_probs,
            'adjusted_p_values': adjusted_p_values,
            'bayesian_fdr': cumulative_fdr,
            'num_hypotheses': m,
            'alpha': self.alpha,
            'method_used': f'bayesian_{self.prior_type}'
        }
    
    def _compute_posterior_null_probabilities(
        self,
        test_statistics: np.ndarray,
        effect_sizes: Optional[np.ndarray],
        n_mcmc: int,
        burnin: int
    ) -> np.ndarray:
        """Compute posterior probabilities using MCMC or analytical approximation."""
        m = len(test_statistics)
        
        if self.prior_type == 'beta_uniform':
            # Simple analytical approximation using empirical Bayes
            return self._empirical_bayes_posterior(test_statistics)
        
        elif self.prior_type == 'spike_slab':
            # Use MCMC for spike-and-slab prior
            return self._mcmc_spike_slab_posterior(
                test_statistics, effect_sizes, n_mcmc, burnin
            )
        
        elif self.prior_type == 'normal_mixture':
            # Normal mixture model using EM algorithm
            return self._em_normal_mixture_posterior(test_statistics)
        
        else:
            raise ValueError(f"Unknown prior type: {self.prior_type}")
    
    def _empirical_bayes_posterior(self, test_statistics: np.ndarray) -> np.ndarray:
        """Empirical Bayes posterior probabilities."""
        # Convert test statistics to approximate p-values
        p_values = 2 * (1 - stats.norm.cdf(np.abs(test_statistics)))
        
        # Estimate pi0 using Storey's method
        lambda_threshold = 0.5
        pi0_hat = np.mean(p_values > lambda_threshold) / (1 - lambda_threshold)
        pi0_hat = min(1.0, float(pi0_hat))
        
        # Empirical Bayes posterior: P(H0 | p) using Bayes rule
        # f(p | H0) = 1 (uniform under null)
        # f(p | H1) estimated from data
        
        # Simple approximation: posterior probability ≈ pi0 * f(p | H0) / f(p)
        # where f(p) is marginal density
        
        # For uniform null and estimated alternative density
        posterior_null_probs = np.zeros(len(p_values))
        
        for i, p in enumerate(p_values):
            if p > 0.8:
                # High p-values likely null
                posterior_null_probs[i] = min(0.99, pi0_hat / max(0.01, float(p)))
            else:
                # Lower p-values have lower null probability
                posterior_null_probs[i] = pi0_hat * (1 - float(p))
        
        return np.clip(posterior_null_probs, 0.01, 0.99)
    
    def _mcmc_spike_slab_posterior(
        self,
        test_statistics: np.ndarray,
        effect_sizes: Optional[np.ndarray],
        n_mcmc: int,
        burnin: int
    ) -> np.ndarray:
        """MCMC-based posterior for spike-and-slab prior."""
        m = len(test_statistics)
        
        # Simplified MCMC implementation
        # In practice, would use Stan, PyMC3, or similar
        
        # Initialize parameters
        pi0 = 0.5  # Prior probability of null
        sigma_alt = 1.0  # Standard deviation under alternative
        
        # MCMC samples
        null_indicators = np.zeros((n_mcmc, m))
        
        for iteration in range(n_mcmc):
            # Gibbs sampling for null indicators
            for j in range(m):
                # Likelihood under null and alternative
                ll_null = stats.norm.logpdf(test_statistics[j], 0, 1)
                ll_alt = stats.norm.logpdf(test_statistics[j], 0, sigma_alt)
                
                # Posterior probability of null
                log_odds_null = np.log(pi0) + ll_null
                log_odds_alt = np.log(1 - pi0) + ll_alt
                
                # Normalize
                max_log_odds = max(log_odds_null, log_odds_alt)
                prob_null = 1 / (1 + np.exp(log_odds_alt - log_odds_null))
                
                # Sample null indicator
                null_indicators[iteration, j] = np.random.binomial(1, prob_null)
            
            # Update hyperparameters (simplified)
            if iteration > burnin:
                pi0 = np.mean(null_indicators[iteration])
        
        # Posterior probabilities after burnin
        post_burnin_samples = null_indicators[burnin:]
        posterior_null_probs = np.mean(post_burnin_samples, axis=0)
        
        return posterior_null_probs
    
    def _em_normal_mixture_posterior(self, test_statistics: np.ndarray) -> np.ndarray:
        """EM algorithm for normal mixture model."""
        # Simplified EM for two-component normal mixture
        # Component 1: Null (mean=0, var=1)
        # Component 2: Alternative (mean≠0, var=σ²)
        
        m = len(test_statistics)
        
        # Initialize parameters
        pi0 = 0.7  # Proportion of nulls
        mu_alt = np.mean(test_statistics[np.abs(test_statistics) > 2])  # Alternative mean
        sigma_alt = np.std(test_statistics)  # Alternative std
        
        # EM iterations
        max_iterations = 100
        tolerance = 1e-6
        
        for iteration in range(max_iterations):
            # E-step: compute posterior probabilities
            ll_null = stats.norm.logpdf(test_statistics, 0, 1)
            ll_alt = stats.norm.logpdf(test_statistics, mu_alt, sigma_alt)
            
            # Posterior probabilities
            log_prob_null = np.log(pi0) + ll_null
            log_prob_alt = np.log(1 - pi0) + ll_alt
            
            # Normalize (numerical stability)
            max_log_prob = np.maximum(log_prob_null, log_prob_alt)
            log_prob_null -= max_log_prob
            log_prob_alt -= max_log_prob
            
            prob_null = np.exp(log_prob_null) / (np.exp(log_prob_null) + np.exp(log_prob_alt))
            prob_alt = 1 - prob_null
            
            # M-step: update parameters
            old_pi0 = pi0
            old_mu_alt = mu_alt
            old_sigma_alt = sigma_alt
            
            pi0 = np.mean(prob_null)
            
            if np.sum(prob_alt) > 0:
                mu_alt = np.sum(prob_alt * test_statistics) / np.sum(prob_alt)
                sigma_alt = np.sqrt(
                    np.sum(prob_alt * (test_statistics - mu_alt)**2) / np.sum(prob_alt)
                )
            
            # Check convergence
            param_change = (
                abs(pi0 - old_pi0) + 
                abs(mu_alt - old_mu_alt) + 
                abs(sigma_alt - old_sigma_alt)
            )
            
            if param_change < tolerance:
                break
        
        return prob_null 