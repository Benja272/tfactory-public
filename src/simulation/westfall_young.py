"""
Westfall-Young Procedures for Advanced FWER Control

This module implements the Westfall-Young **maxT** procedures for controlling the
Family-Wise Error Rate. The null is resampled data, not an assumed dependence
structure: it comes from P7a's shared-index panel, where one row index is drawn
per replicate and applied to every column, so the cross-strategy dependence that
gives maxT its power over Bonferroni survives resampling.

**What was here before, and why it is gone (task 7b.8).** The previous
implementation drew resampled p-values from a Gaussian COPULA fitted to a
correlation matrix which, in the common case, came from ``_rank_correlation_estimate``
- a function that ignored its argument and returned a matrix of 0.1 off-diagonal
entries. That is not a resampling procedure: it invents the dependence it is
supposed to measure, and every "correlation-aware" critical value it produced was
a function of the constant 0.1 rather than of the data. The copula, the correlation
estimators and the step-up variant built on them have been deleted rather than
repaired, because there was nothing in them to repair.

**minP is deliberately out of scope (design D10).** The other classical
Westfall-Young statistic ranks hypotheses by resampled p-value rather than by
studentized statistic. It is not implemented here, and the reason is that it
cannot be verified: no faithful native-Python oracle exists (R's
``multtest::mt.minP`` is the only reference implementation), so a Python version
would be a construction nobody could check. Studentized maxT is sufficient for
every family this codebase tests - all of them studentize a mean, so the
statistics are already on a common scale, which is the condition under which maxT
and minP agree closely. Recording the decision here is the point: the absence is a
choice, not an oversight, and there is no half-built branch to mistake for one.

References:
- Westfall, P. H. and Young, S. S. (1993). Resampling-Based Multiple Testing.
- Romano, J. P. and Wolf, M. (2016). Efficient computation of adjusted p-values.
"""

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

from src.simulation.hypothesis_families import SharedIndexNullPanel
from src.simulation.resampling import Alternative, resampling_p_value
from src.simulation.romano_wolf import (
    _degenerate_hypotheses,
    _oriented,
    _rejection_count_budget,
    reject_alpha_outside_the_unit_interval,
    romano_wolf_stepdown,
)

WY_METHODS = ("free_step_down", "single_step")


def ensure_wy_maxt_token_registered() -> None:
    """Idempotently register the P7b Westfall-Young cache token (``wy_maxt``).

    Deferred import with an external call site, following the P3 convention used
    throughout this package.
    """
    from src.core.cache.algo_registry import register_algo_token

    register_algo_token("wy_maxt", "v2")


@dataclass
class WestfallYoungResult:
    """Results from Westfall-Young maxT procedures.

    ``power_estimate`` is ``Optional`` and always ``None`` (D8): power is the
    rejection rate under an ALTERNATIVE of known effect size, and this procedure
    only ever sees a null. The previous field held ``rejections / estimated
    non-nulls``, with the non-null count itself estimated from the same p-values -
    a number that rose whenever the procedure rejected more, whether or not
    anything was true.

    ``non_verdict_hypotheses`` lists the hypotheses neither branch could test — no
    orderable statistic, or a null column with no finite draw. Their adjusted
    p-values are NaN, which is not the same claim as "not rejected".
    """

    rejected_hypotheses: List[int]
    adjusted_p_values: np.ndarray
    critical_values: np.ndarray
    step_sequence: List[Tuple[int, float, float, bool]]  # (idx, statistic, critical, rejected)
    observed_statistics: np.ndarray
    num_hypotheses: int
    alpha: float
    method_used: str  # 'free_step_down' or 'single_step'
    n_bootstrap: int
    computational_time: float
    non_verdict_hypotheses: List[int]
    power_estimate: Optional[float] = None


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


@dataclass
class BayesianFDRResult:
    """Results from Bayesian FDR control on posterior null probabilities."""

    rejected_hypotheses: List[int]
    posterior_null_probabilities: np.ndarray
    adjusted_p_values: np.ndarray
    bayesian_fdr: float
    num_hypotheses: int
    alpha: float
    method_used: str


class WestfallYoungProcedure:
    """
    Westfall-Young maxT procedures for FWER control over a resampled null.

    Two variants, both genuine maxT and neither minP (see the module docstring):

    - ``free_step_down``: at each step the maximum is taken over the hypotheses NOT
      YET rejected, so the threshold relaxes as hypotheses are peeled off. This is
      the Westfall-Young free step-down procedure, and on studentized statistics it
      IS the Romano-Wolf step-down - the two literatures describe the same
      algorithm. It therefore delegates to the shared kernel in ``romano_wolf``
      rather than carrying a second copy that could drift from it.
    - ``single_step``: the maximum is taken over ALL hypotheses at every step. More
      conservative and never more powerful, kept because it is the construction
      whose FWER control needs no subset-pivotality argument.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        method: str = "free_step_down",
        random_state: Optional[int] = None,
    ):
        """
        Initialize Westfall-Young procedure.

        Args:
            alpha: Significance level in (0, 1), exclusive at both ends
            method: 'free_step_down' or 'single_step'
            random_state: Retained for reproducibility bookkeeping only. This
                procedure draws nothing: its null arrives fully formed in the
                panel, whose own root seed is the reproducible one.

        Raises:
            ValueError: on an unknown method, or an alpha that is not a probability.
        """
        if method not in WY_METHODS:
            raise ValueError(f"method must be one of {WY_METHODS}, got {method!r}")
        reject_alpha_outside_the_unit_interval(alpha, "WestfallYoungProcedure")

        self.alpha = alpha
        self.method = method
        self.random_state = random_state

    def maxt_procedure(self, null_panel: SharedIndexNullPanel, alternative: str = "two-sided") -> WestfallYoungResult:
        """
        Apply the Westfall-Young maxT procedure to a P7a shared-index null panel.

        Args:
            null_panel: The panel ``BootstrapNullGenerator.generate_null_panel``
                returned for the family under test. Both sides of every comparison
                come from it: ``observed_statistics`` for the observed side and
                ``studentized_null_statistics`` (Eq. 5, located at 0) for the null.
                This procedure forks no null of its own — the shared row index is
                what makes maxT beat Bonferroni under dependence, and re-drawing
                here would throw it away.
            alternative: 'two-sided', 'greater' or 'less'.

        Returns:
            WestfallYoungResult with adjusted p-values and rejections.

        Raises:
            TypeError: if handed anything other than a ``SharedIndexNullPanel``.
        """
        if not isinstance(null_panel, SharedIndexNullPanel):
            raise TypeError(
                "WestfallYoungProcedure.maxt_procedure requires a SharedIndexNullPanel from "
                "BootstrapNullGenerator.generate_null_panel, got "
                f"{type(null_panel).__name__}. The Westfall-Young null must be resampled data with one "
                "shared row index per replicate; a bare array of statistics cannot show where it came from."
            )

        start_time = time.time()

        observed = np.asarray(null_panel.observed_statistics, dtype=float)
        nulls = np.asarray(null_panel.studentized_null_statistics, dtype=float)

        if self.method == "free_step_down":
            decision = romano_wolf_stepdown(observed, nulls, alternative=alternative, alpha=self.alpha)
            adjusted_p_values = decision.adjusted_p_values
            critical_values = decision.critical_values
            rejected = decision.rejected
            step_sequence = list(decision.steps)
            degenerate = decision.degenerate
        else:
            adjusted_p_values, critical_values, rejected, step_sequence, degenerate = self._single_step(
                observed, nulls, alternative
            )

        return WestfallYoungResult(
            rejected_hypotheses=[int(index) for index in np.where(rejected)[0]],
            adjusted_p_values=adjusted_p_values,
            critical_values=critical_values,
            step_sequence=step_sequence,
            observed_statistics=observed,
            num_hypotheses=int(observed.size),
            alpha=self.alpha,
            method_used=self.method,
            n_bootstrap=int(nulls.shape[0]),
            computational_time=time.time() - start_time,
            non_verdict_hypotheses=[int(index) for index in np.where(degenerate)[0]],
        )

    def _single_step(
        self, observed: np.ndarray, nulls: np.ndarray, alternative: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, float, float, bool]], np.ndarray]:
        """Single-step maxT: one threshold, taken over ALL TESTABLE hypotheses.

        Every testable hypothesis is compared to the same extremal null, so there is
        no step order and no early termination — which is why every critical value is
        real here and none is NaN for a hypothesis that was tested. Monotonicity is
        automatic: the adjusted p-value is a non-decreasing function of the statistic
        alone.

        The maximum is taken over the testable columns only, for exactly the reason
        ``romano_wolf_stepdown`` does it (``_degenerate_hypotheses``): there is ONE
        threshold here, so a single column with no finite null draw used to make that
        one threshold +/-inf and no hypothesis in the family could be rejected. A
        degenerate hypothesis gets the same explicit non-verdict it gets in the
        step-down — NaN adjusted p-value, NaN critical value, no rejection.

        ``alpha`` is re-validated at use, not only at construction. It is a public
        attribute; moved to 1.0 afterwards it made ``_rejection_count_budget`` index
        one past the end of the order statistic, and the IndexError that came out
        named an array bound rather than the parameter. The shared kernel already
        re-guards, which is why the ``free_step_down`` branch was immune.
        """
        reject_alpha_outside_the_unit_interval(self.alpha, "WestfallYoungProcedure._single_step")

        statistics, oriented_nulls, downward = _oriented(observed, nulls, alternative)
        degenerate = _degenerate_hypotheses(statistics, oriented_nulls)
        if degenerate.all():
            raise ValueError(
                f"no hypothesis in this family can be tested: all {observed.size} have either a NaN "
                "statistic or a null column with no finite draw, so there is no extremal null to compare "
                "anything against. Check the input series rather than the procedure."
            )

        testable = ~degenerate
        remaining = oriented_nulls[:, testable]
        extrema = np.max(remaining, axis=1) if downward else np.min(remaining, axis=1)

        valid = extrema[np.isfinite(extrema)]
        budget = _rejection_count_budget(int(valid.size), self.alpha)
        if budget < 0:
            critical = np.inf if downward else -np.inf
        else:
            ordered = np.sort(valid)[::-1] if downward else np.sort(valid)
            critical = float(ordered[budget])

        adjusted_p_values = np.full(observed.size, np.nan)
        critical_values = np.full(observed.size, np.nan)
        rejected = np.zeros(observed.size, dtype=bool)
        step_sequence: List[Tuple[int, float, float, bool]] = []

        for index in np.flatnonzero(testable):
            adjusted_p_values[index] = resampling_p_value(
                observed=float(statistics[index]),
                null_stats=extrema,
                alternative=Alternative.GREATER if downward else Alternative.LESS,
                n_attempted=int(extrema.size),
            ).p_value
            critical_values[index] = critical
            rejected[index] = bool(statistics[index] > critical) if downward else bool(statistics[index] < critical)
            step_sequence.append((int(index), float(statistics[index]), critical, bool(rejected[index])))

        return adjusted_p_values, critical_values, rejected, step_sequence, degenerate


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
        adaptation_method: str = "storey",
        lambda_range: Tuple[float, float] = (0.0, 0.95),
        random_state: Optional[int] = None,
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
        self, p_values: np.ndarray, sequential: bool = False, stopping_criterion: Optional[str] = None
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
            result = self._sequential_adaptive_fdr(p_values, pi0_hat, stopping_criterion)
        else:
            result = self._batch_adaptive_fdr(p_values, pi0_hat)

        return AdaptiveFDRResult(
            rejected_hypotheses=result["rejected"],
            adjusted_p_values=result["adjusted_p_values"],
            adaptive_threshold=result["adaptive_threshold"],
            estimated_pi0=pi0_hat,
            num_hypotheses=m,
            alpha=self.alpha,
            method_used="sequential" if sequential else "batch",
            adaptation_method=self.adaptation_method,
            stopping_time=result.get("stopping_time"),
        )

    def _estimate_pi0(self, p_values: np.ndarray) -> float:
        """Estimate proportion of null hypotheses."""
        if self.adaptation_method == "storey":
            return self._storey_pi0_estimator(p_values)
        elif self.adaptation_method == "bootstrap":
            return self._bootstrap_pi0_estimator(p_values)
        elif self.adaptation_method == "two_stage":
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
            rejected_indices = sorted_indices[: max_rejection_idx + 1]
        else:
            rejected_indices = []

        # Compute adjusted p-values
        adjusted_p_values = np.zeros(m)
        for i in range(m):
            adjusted_p_values[sorted_indices[i]] = min(
                1.0, min(m / (j + 1) * sorted_p_values[j] / pi0_hat for j in range(i, m))
            )

        return {
            "rejected": list(rejected_indices),
            "adjusted_p_values": adjusted_p_values,
            "adaptive_threshold": adaptive_threshold,
        }

    def _sequential_adaptive_fdr(
        self, p_values: np.ndarray, pi0_hat: float, stopping_criterion: Optional[str]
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
            current_rejected = current_result["rejected"]

            # Update rejected set
            rejected_indices = current_rejected

            # Check stopping criterion
            if stopping_criterion == "fixed_horizon" and t == m:
                stopping_time = t
                break
            elif stopping_criterion == "anytime_valid":
                # Implement anytime-valid stopping rule
                if self._anytime_valid_stopping_rule(current_p_values, rejected_indices, t):
                    stopping_time = t
                    break

        # Final adjusted p-values
        final_p_values = p_values[:stopping_time] if stopping_time else p_values
        adjusted_p_values = self._batch_adaptive_fdr(final_p_values, pi0_hat)["adjusted_p_values"]

        # Pad adjusted p-values if stopped early
        if stopping_time and stopping_time < m:
            full_adjusted = np.ones(m)
            full_adjusted[:stopping_time] = adjusted_p_values
            adjusted_p_values = full_adjusted

        return {
            "rejected": rejected_indices,
            "adjusted_p_values": adjusted_p_values,
            "adaptive_threshold": adaptive_threshold,
            "stopping_time": stopping_time,
        }

    def _anytime_valid_stopping_rule(
        self, p_values: np.ndarray, rejected_indices: List[int], current_time: int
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
        prior_type: str = "beta_uniform",
        hyperparameters: Optional[Dict[str, float]] = None,
        random_state: Optional[int] = None,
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
        burnin: int = 1000,
    ) -> BayesianFDRResult:
        """
        Bayesian FDR control using posterior probabilities.

        Args:
            test_statistics: Observed test statistics
            effect_sizes: Optional effect size estimates
            n_mcmc: Number of MCMC samples
            burnin: Burnin period for MCMC

        Returns:
            BayesianFDRResult with the rejections, posterior null probabilities and achieved FDR
        """
        m = len(test_statistics)

        # Compute posterior probabilities of null hypotheses
        posterior_null_probs = self._compute_posterior_null_probabilities(test_statistics, effect_sizes, n_mcmc, burnin)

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
                expected_fdr = np.mean(sorted_probs[: (i + 1)])

            if expected_fdr <= self.alpha:
                rejected_indices.append(sorted_indices[i])
                cumulative_fdr = expected_fdr
            else:
                break

        # Compute Bayesian adjusted p-values (posterior probabilities)
        adjusted_p_values = posterior_null_probs.copy()

        return BayesianFDRResult(
            rejected_hypotheses=rejected_indices,
            posterior_null_probabilities=posterior_null_probs,
            adjusted_p_values=adjusted_p_values,
            bayesian_fdr=cumulative_fdr,
            num_hypotheses=m,
            alpha=self.alpha,
            method_used=f"bayesian_{self.prior_type}",
        )

    def _compute_posterior_null_probabilities(
        self, test_statistics: np.ndarray, effect_sizes: Optional[np.ndarray], n_mcmc: int, burnin: int
    ) -> np.ndarray:
        """Compute posterior probabilities using MCMC or analytical approximation."""

        if self.prior_type == "beta_uniform":
            # Simple analytical approximation using empirical Bayes
            return self._empirical_bayes_posterior(test_statistics)

        elif self.prior_type == "spike_slab":
            # Use MCMC for spike-and-slab prior
            return self._mcmc_spike_slab_posterior(test_statistics, effect_sizes, n_mcmc, burnin)

        elif self.prior_type == "normal_mixture":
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
        self, test_statistics: np.ndarray, effect_sizes: Optional[np.ndarray], n_mcmc: int, burnin: int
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

                # Posterior probability of null.
                # Sigmoid form 1/(1+exp(L_alt - L_null)) == softmax over {null, alt};
                # it works on the log-odds difference, so it is numerically stable by
                # construction and needs no max-subtraction (unlike the explicit softmax
                # in _em_normal_mixture_posterior, which exponentiates each term separately).
                log_odds_null = np.log(pi0) + ll_null
                log_odds_alt = np.log(1 - pi0) + ll_alt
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
                sigma_alt = np.sqrt(np.sum(prob_alt * (test_statistics - mu_alt) ** 2) / np.sum(prob_alt))

            # Check convergence
            param_change = abs(pi0 - old_pi0) + abs(mu_alt - old_mu_alt) + abs(sigma_alt - old_sigma_alt)

            if param_change < tolerance:
                break

        return prob_null
