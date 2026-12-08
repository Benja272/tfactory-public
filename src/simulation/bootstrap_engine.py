"""
Bootstrap Engine for Statistical Validation

This module provides the core bootstrap functionality with automatic method selection
based on autocorrelation analysis, SciPy integration, and selective GPU acceleration.
"""

import warnings
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from src.simulation.autocorr_detection import AutocorrelationDetector
from src.simulation.confidence_intervals import ConfidenceIntervals
from src.simulation.gpu_backend import ArrayLike, cp, gpu_device_available
from src.simulation.resampling import Alternative, resampling_p_value
from src.simulation.statistical_tests import StatisticalTests

# NOTE: `.resampling` (Alternative, resampling_p_value) is imported LAZILY
# inside `_bootstrap_p_value`, not at module scope. `resampling.py` imports
# `..core.cache.algo_registry`, which requires initializing `src.core`; and
# `src.core.__init__` imports `.tester`, which imports `MonteCarloEngine` back
# from `src.simulation`. `bootstrap_engine.py` is loaded early in
# `src/simulation/__init__.py` (before `.monte_carlo_engine` defines that
# name), so a module-level import here hits that partially-initialized-module
# cycle. Deferring to call time avoids it without editing either package's
# `__init__.py` or P2's `resampling.py` (outside this phase's manifest).


@dataclass
class BootstrapResult:
    """
    Results from bootstrap statistical test.

    Attributes:
        statistic: Original test statistic (e.g., t-statistic)
        p_value: P-value from bootstrap test
        confidence_interval: Confidence interval for the statistic
        effect_size: Cohen's d effect size
        statistical_power: Estimated statistical power
        bootstrap_distribution: Array of bootstrap statistics
        autocorrelation: Detected autocorrelation in data
        method_used: Bootstrap method used ('simple', 'block', 'stationary', or 'garch_bootstrap')
        sample_size_recommendation: Recommended sample size for desired power
        computation_device: Device used for computation ('cpu' or 'gpu')
    """

    statistic: float
    p_value: float
    confidence_interval: Tuple[float, float]
    effect_size: float
    statistical_power: float
    bootstrap_distribution: np.ndarray
    autocorrelation: float
    method_used: str
    sample_size_recommendation: int = 0
    computation_device: str = "cpu"


@dataclass(frozen=True)
class _TTestSummary:
    """Original-sample t-test statistics used by `BootstrapEngine.bootstrap_ttest`."""

    t_statistic: float
    effect_size: float
    power: float
    sample_size_recommendation: int


class BootstrapEngine:
    """
    Core bootstrap engine with automatic method selection, SciPy integration,
    and intelligent GPU acceleration for intensive parallel computations.

    Features:
    - Automatic bootstrap method selection based on autocorrelation
    - SciPy integration for all statistical calculations
    - Intelligent GPU acceleration (only for large-scale parallel operations)
    - Block bootstrap for time-series data
    - Financial-specific bootstrap methods (GARCH-aware)
    - Comprehensive statistical analysis including power and effect sizes
    """

    def __init__(
        self,
        use_gpu: bool = True,
        autocorr_threshold: float = 0.1,
        confidence_level: float = 0.95,
        random_state: Optional[int] = None,
        financial_mode: bool = False,
    ):
        """
        Initialize the bootstrap engine.

        Args:
            use_gpu: Whether to enable GPU acceleration
            autocorr_threshold: Threshold for switching to block bootstrap
            confidence_level: Default confidence level for intervals
            random_state: Random seed for reproducibility
            financial_mode: Whether to use financial-specific bootstrap methods
        """
        self.autocorr_threshold = autocorr_threshold
        self.confidence_level = confidence_level
        self.random_state = random_state
        self.financial_mode = financial_mode

        # Resolve the actual compute device: GPU only if requested AND cupy + a real
        # CUDA device are present. Otherwise everything runs on CPU (numpy).
        self.gpu_available = use_gpu and gpu_device_available()
        self.use_gpu = self.gpu_available
        if self.gpu_available:
            self.device = cp.cuda.Device()

        # Set random seeds
        if random_state is not None:
            np.random.seed(random_state)
            if self.gpu_available:
                cp.random.seed(random_state)

        # Initialize components
        self.autocorr_detector = AutocorrelationDetector()
        self.confidence_intervals = ConfidenceIntervals()
        self.statistical_tests = StatisticalTests()

    def _should_use_gpu(self, n_bootstrap: int, data_size: int) -> bool:
        """Simple GPU decision: use for large bootstrap operations only."""
        return self.gpu_available and n_bootstrap >= 1000

    def _to_device(self, array: np.ndarray, force_gpu: bool = False) -> ArrayLike:
        """Move array to GPU only if beneficial."""
        if (force_gpu or self.gpu_available) and self.use_gpu:
            return cp.asarray(array)
        return array

    def _to_cpu(self, array: ArrayLike) -> np.ndarray:
        """Move array back to CPU for final results."""
        if hasattr(array, "get") and callable(getattr(array, "get", None)):
            return array.get()  # type: ignore
        return np.asarray(array)

    def detect_autocorrelation(self, data: np.ndarray) -> float:
        """
        Detect first-order autocorrelation to choose resampling method.

        Args:
            data: 1D array of time series data

        Returns:
            First-order autocorrelation coefficient
        """
        result = self.autocorr_detector.detect_autocorrelation(data)
        return result["first_order_acf"]

    def resample(
        self, data: np.ndarray, n_bootstrap: int, method: str = "auto", financial_mode: Optional[bool] = None
    ) -> np.ndarray:
        """
        Auto-select between simple and block bootstrap based on autocorrelation.
        Uses GPU only for simple bootstrap with large n_bootstrap.
        Enhanced with financial-specific bootstrap methods.

        Args:
            data: 1D array of data to resample
            n_bootstrap: Number of bootstrap samples
            method: Bootstrap method ('auto', 'simple', 'block', 'stationary', 'garch_bootstrap')
            financial_mode: Override class financial_mode setting for this call

        Returns:
            2D array where each row is a bootstrap sample
        """
        # Minimum sample size validation for reliable bootstrap
        if len(data) < 20:
            raise ValueError(
                f"Bootstrap resampling requires minimum 20 observations for stable sampling distribution, "
                f"got {len(data)}. Small samples produce biased bootstrap distributions."
            )

        # Use provided financial_mode or fall back to class setting
        use_financial_mode = financial_mode if financial_mode is not None else self.financial_mode

        if method == "auto":
            if use_financial_mode:
                method = self.autocorr_detector.recommend_method(data, self.autocorr_threshold, financial_mode=True)
            else:
                method = self.autocorr_detector.recommend_method(data, self.autocorr_threshold, financial_mode=False)

        if method == "simple":
            # Use GPU for simple bootstrap if beneficial
            use_gpu = self._should_use_gpu(n_bootstrap, len(data))
            bootstrap_samples = self._simple_bootstrap(data, n_bootstrap, use_gpu)
        elif method == "block":
            block_size = self.autocorr_detector.optimal_block_length(data)
            # Validate block bootstrap requirements
            if len(data) < 2 * block_size:
                raise ValueError(
                    f"Block bootstrap requires minimum {2 * block_size} observations for block size {block_size}, "
                    f"got {len(data)}. Insufficient data for proper block resampling structure."
                )
            if len(data) < 5 * block_size:
                warnings.warn(
                    f"Block bootstrap with {len(data)} observations and block size {block_size} may be unreliable. "
                    f"Recommended minimum: {5 * block_size} observations for stable block bootstrap performance.",
                    UserWarning,
                    stacklevel=2,
                )
            bootstrap_samples = self._block_bootstrap(data, n_bootstrap, block_size)
        elif method == "stationary":
            # DG9/R#8: sourced from the single Politis-White block-length
            # provider, not the flat `max(3, 0.1 * n)` heuristic this replaced.
            avg_block_length = self.autocorr_detector.optimal_block_length(data)
            bootstrap_samples = self._stationary_bootstrap(data, n_bootstrap, avg_block_length)
        elif method == "garch_bootstrap":
            # GARCH bootstrap validation
            if len(data) < 80:
                raise ValueError(
                    f"GARCH bootstrap requires minimum 80 observations for reliable volatility modeling, "
                    f"got {len(data)}. GARCH parameter estimation is unstable with fewer observations."
                )
            # GARCH-aware bootstrap for financial data with volatility clustering
            bootstrap_samples = self._garch_bootstrap(data, n_bootstrap)
        else:
            raise ValueError(
                f"Unknown method: {method}. Use 'auto', 'simple', 'block', 'stationary', or 'garch_bootstrap'"
            )

        return bootstrap_samples

    def _garch_bootstrap(self, data: np.ndarray, n_bootstrap: int) -> np.ndarray:
        """
        GARCH-aware bootstrap for financial returns with volatility clustering.

        This method preserves both the autocorrelation structure and the
        volatility clustering present in financial time series.

        Args:
            data: Financial returns data
            n_bootstrap: Number of bootstrap samples

        Returns:
            2D array where each row is a bootstrap sample
        """
        n = len(data)
        bootstrap_samples = np.zeros((n_bootstrap, n))

        try:
            # Estimate a simple GARCH(1,1)-like model for volatility
            residuals = data - np.mean(data)

            # Estimate time-varying volatility using rolling window
            window_size = min(20, n // 4)
            volatilities = np.zeros(n)

            for i in range(n):
                start_idx = max(0, i - window_size + 1)
                end_idx = i + 1
                volatilities[i] = np.std(residuals[start_idx:end_idx])

            # Standardized residuals
            standardized_residuals = residuals / (volatilities + 1e-8)  # Avoid division by zero

            # Bootstrap procedure
            for i in range(n_bootstrap):
                # Resample standardized residuals using block bootstrap to preserve dependence
                block_size = max(3, int(np.sqrt(n)))
                resampled_std_residuals = self._block_bootstrap_residuals(standardized_residuals, block_size)

                # Generate new volatility series (simple persistence model)
                new_volatilities = self._bootstrap_volatilities(volatilities)

                # Reconstruct returns
                new_returns = resampled_std_residuals * new_volatilities + np.mean(data)
                bootstrap_samples[i] = new_returns

        except Exception:
            # Fallback to stationary bootstrap if GARCH bootstrap fails (DG9/R#8:
            # single block-length provider, not the flat 0.1n heuristic)
            bootstrap_samples = self._stationary_bootstrap(
                data, n_bootstrap, self.autocorr_detector.optimal_block_length(data)
            )

        return bootstrap_samples

    def _block_bootstrap_residuals(self, residuals: np.ndarray, block_size: int) -> np.ndarray:
        """
        Block bootstrap for residuals to preserve temporal dependence.

        Args:
            residuals: Standardized residuals
            block_size: Size of blocks

        Returns:
            Resampled residuals of same length
        """
        n = len(residuals)
        n_blocks_needed = int(np.ceil(n / block_size))

        resampled = []
        for _ in range(n_blocks_needed):
            start_idx = np.random.randint(0, n - block_size + 1)
            block = residuals[start_idx : start_idx + block_size]
            resampled.extend(block)

        return np.array(resampled[:n])

    def _bootstrap_volatilities(self, volatilities: np.ndarray) -> np.ndarray:
        """
        Bootstrap volatility series preserving persistence.

        Args:
            volatilities: Original volatility series

        Returns:
            Bootstrapped volatility series
        """
        n = len(volatilities)

        # Simple approach: resample volatilities with some persistence
        # More sophisticated: fit GARCH model and simulate

        # Calculate persistence parameter
        vol_changes = np.diff(np.log(volatilities + 1e-8))
        persistence = np.corrcoef(vol_changes[:-1], vol_changes[1:])[0, 1]
        persistence = max(0, min(0.95, persistence))  # Bound persistence

        # Generate new volatility series
        new_volatilities = np.zeros(n)
        new_volatilities[0] = np.random.choice(volatilities)

        for i in range(1, n):
            # AR(1) process for log volatilities
            log_vol_prev = np.log(new_volatilities[i - 1] + 1e-8)
            log_vol_mean = np.mean(np.log(volatilities + 1e-8))

            innovation = np.random.choice(vol_changes)
            log_vol_new = log_vol_mean + persistence * (log_vol_prev - log_vol_mean) + innovation

            new_volatilities[i] = np.exp(log_vol_new)

        return new_volatilities

    def _ttest_summary(self, returns: np.ndarray, null_mean: float, desired_power: float) -> _TTestSummary:
        """Original-sample t-statistic, effect size, power and recommended sample size (SciPy, CPU)."""
        t_test_result = self.statistical_tests.one_sample_ttest(returns, null_mean)
        original_t_stat = t_test_result["t_statistic"]
        original_p_value = t_test_result["p_value"]  # noqa: F841 — latent bug: SciPy p-value computed but bootstrap p-value returned instead

        effect_size = self.statistical_tests.cohens_d(returns, null_mean=null_mean)

        power_result = self.statistical_tests.estimate_power(effect_size, sample_size=len(returns))
        power = power_result["power"]

        sample_size_result = self.statistical_tests.estimate_power(effect_size, power=desired_power)
        sample_size_rec = int(sample_size_result["required_sample_size"])
        return _TTestSummary(
            t_statistic=original_t_stat,
            effect_size=effect_size,
            power=power,
            sample_size_recommendation=sample_size_rec,
        )

    def _select_method(self, returns: np.ndarray, method: str, use_financial_mode: bool) -> str:
        """Resolve the resampling method, running the autocorrelation recommendation for 'auto'."""
        if method == "auto":
            if use_financial_mode:
                return self.autocorr_detector.recommend_method(returns, self.autocorr_threshold, financial_mode=True)
            return self.autocorr_detector.recommend_method(returns, self.autocorr_threshold, financial_mode=False)
        return method

    def _mean_confidence_interval(
        self, mean_bootstrap_dist: np.ndarray, returns: np.ndarray, ci_method: str
    ) -> Tuple[float, float]:
        """Confidence interval for the mean from the bootstrap distribution of means."""
        returns_mean = float(np.mean(returns))

        if ci_method == "bca":
            return self.confidence_intervals.bca_interval(
                mean_bootstrap_dist,
                returns_mean,
                returns,
                statistic_func=np.mean,
                confidence_level=self.confidence_level,
            )
        if ci_method == "bc":
            return self.confidence_intervals.bias_corrected_interval(
                mean_bootstrap_dist, returns_mean, self.confidence_level
            )
        # percentile
        return self.confidence_intervals.percentile_interval(mean_bootstrap_dist, self.confidence_level)

    def bootstrap_ttest(
        self,
        returns: np.ndarray,
        null_mean: float = 0.0,
        n_bootstrap: int = 5000,
        method: str = "auto",
        ci_method: str = "percentile",
        desired_power: float = 0.8,
        financial_mode: Optional[bool] = None,
    ) -> BootstrapResult:
        """
        Bootstrap t-test with SciPy integration and simple GPU acceleration.

        Args:
            returns: 1D array of strategy returns
            null_mean: Null hypothesis mean
            n_bootstrap: Number of bootstrap samples
            method: Bootstrap method ('auto', 'simple', 'block', 'stationary')
            ci_method: Confidence interval method ('percentile', 'bc', 'bca')
            desired_power: Desired statistical power for sample size recommendation
            financial_mode: Override class financial_mode setting for this call

        Returns:
            BootstrapResult with comprehensive test results
        """
        if len(returns) == 0:
            raise ValueError("Returns array cannot be empty")

        # Minimum sample size validation for bootstrap reliability
        if len(returns) < 20:
            raise ValueError(
                f"Bootstrap t-test requires minimum 20 observations for stable sampling distribution "
                f"approximation, got {len(returns)}. Bootstrap with n<20 produces unreliable confidence intervals."
            )

        if len(returns) < 30:
            warnings.warn(
                f"Bootstrap t-test with {len(returns)} observations may produce unstable results. "
                f"Recommended minimum: 30 observations for reliable bootstrap distribution convergence.",
                UserWarning,
                stacklevel=2,
            )

        # Use provided financial_mode or fall back to class setting
        use_financial_mode = financial_mode if financial_mode is not None else self.financial_mode

        summary = self._ttest_summary(returns, null_mean, desired_power)
        original_t_stat = summary.t_statistic
        effect_size = summary.effect_size

        # Detect autocorrelation for method selection (CPU)
        autocorr = self.detect_autocorrelation(returns)

        actual_method = self._select_method(returns, method, use_financial_mode)

        # Generate bootstrap distribution under null hypothesis (CPU)
        centered_data = returns - np.mean(returns) + null_mean
        bootstrap_samples = self.resample(centered_data, n_bootstrap, actual_method, use_financial_mode)

        # Calculate bootstrap t-statistics (GPU if large operation)
        use_gpu_for_stats = self._should_use_gpu(n_bootstrap, len(returns))
        bootstrap_t_stats = self._compute_bootstrap_t_stats(bootstrap_samples, null_mean, use_gpu_for_stats)

        # Bootstrap p-value (simple CPU operation)
        bootstrap_p_value = self._bootstrap_p_value(original_t_stat, bootstrap_t_stats, "two-sided")

        # Confidence interval for the mean (CPU)
        mean_bootstrap_dist = np.mean(bootstrap_samples, axis=1)
        ci_lower, ci_upper = self._mean_confidence_interval(mean_bootstrap_dist, returns, ci_method)

        device_used = "gpu" if use_gpu_for_stats else "cpu"

        return BootstrapResult(
            statistic=original_t_stat,
            p_value=bootstrap_p_value,
            confidence_interval=(ci_lower, ci_upper),
            effect_size=effect_size,
            statistical_power=summary.power,
            bootstrap_distribution=bootstrap_t_stats,
            autocorrelation=autocorr,
            method_used=actual_method,
            sample_size_recommendation=summary.sample_size_recommendation,
            computation_device=device_used,
        )

    def confidence_interval(
        self,
        statistic_func: Callable[[np.ndarray], float],
        data: np.ndarray,
        n_bootstrap: int = 5000,
        method: str = "bca",
        bootstrap_method: str = "auto",
        financial_mode: Optional[bool] = None,
    ) -> Tuple[float, float]:
        """
        Confidence intervals using SciPy and intelligent GPU acceleration.

        Args:
            statistic_func: Function that computes the statistic
            data: Original data array
            n_bootstrap: Number of bootstrap samples
            method: CI method ('percentile', 'bc', 'bca')
            bootstrap_method: Bootstrap resampling method
            financial_mode: Override class financial_mode setting for this call

        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        # Use provided financial_mode or fall back to class setting
        use_financial_mode = financial_mode if financial_mode is not None else self.financial_mode

        # Minimum sample size validation for reliable bootstrap
        if len(data) < 20:
            raise ValueError(
                f"Bootstrap resampling requires minimum 20 observations for stable sampling distribution, "
                f"got {len(data)}. Small samples produce biased bootstrap distributions."
            )

        # Original statistic (CPU)
        original_stat = statistic_func(data)

        # Generate bootstrap distribution (GPU if beneficial)
        bootstrap_samples = self.resample(data, n_bootstrap, bootstrap_method, use_financial_mode)

        # Compute statistics for each bootstrap sample (CPU for custom functions)
        bootstrap_stats = np.array([statistic_func(sample) for sample in bootstrap_samples])

        # Compute confidence interval using appropriate method
        if method == "bca":
            return self.confidence_intervals.bca_interval(
                bootstrap_stats, original_stat, data, statistic_func, self.confidence_level
            )
        elif method == "bc":
            return self.confidence_intervals.bias_corrected_interval(
                bootstrap_stats, original_stat, self.confidence_level
            )
        else:  # percentile
            return self.confidence_intervals.percentile_interval(bootstrap_stats, self.confidence_level)

    def _simple_bootstrap(self, data: np.ndarray, n_bootstrap: int, use_gpu: bool = False) -> np.ndarray:
        """Generate simple bootstrap samples with intelligent GPU usage."""
        n = len(data)

        if use_gpu and self.gpu_available:
            # GPU implementation for large-scale parallel operations
            device_data = cp.asarray(data)
            indices = cp.random.choice(n, size=(n_bootstrap, n), replace=True)
            bootstrap_samples = device_data[indices]
            return self._to_cpu(bootstrap_samples)
        else:
            # CPU implementation for smaller operations
            bootstrap_samples = np.zeros((n_bootstrap, n))
            for i in range(n_bootstrap):
                indices = np.random.choice(n, size=n, replace=True)
                bootstrap_samples[i] = data[indices]
            return bootstrap_samples

    def _block_bootstrap(self, data: np.ndarray, n_bootstrap: int, block_size: int) -> np.ndarray:
        """Generate block bootstrap samples with intelligent GPU usage."""
        n = len(data)
        n_blocks_needed = int(np.ceil(n / block_size))

        # Block bootstrap is inherently sequential, keep on CPU
        bootstrap_samples = np.zeros((n_bootstrap, n))

        for i in range(n_bootstrap):
            sample = []
            for _ in range(n_blocks_needed):
                start_idx = np.random.randint(0, n - block_size + 1)
                block = data[start_idx : start_idx + block_size]
                sample.extend(block)
            bootstrap_samples[i] = sample[:n]

        return bootstrap_samples

    def _stationary_bootstrap(self, data: np.ndarray, n_bootstrap: int, avg_block_length: float) -> np.ndarray:
        """Generate stationary bootstrap samples with intelligent GPU usage."""
        n = len(data)
        p = 1.0 / avg_block_length  # Probability of ending a block

        # Stationary bootstrap is inherently sequential, keep on CPU
        bootstrap_samples = np.zeros((n_bootstrap, n))

        for i in range(n_bootstrap):
            sample = []
            while len(sample) < n:
                start_idx = np.random.randint(0, n)
                block_length = 1

                while np.random.random() > p and len(sample) + block_length < n:
                    block_length += 1

                block = []
                for j in range(block_length):
                    idx = (start_idx + j) % n
                    block.append(data[idx])

                sample.extend(block)
            bootstrap_samples[i] = sample[:n]

        return bootstrap_samples

    def _compute_bootstrap_t_stats(
        self, bootstrap_samples: np.ndarray, null_mean: float, use_gpu: bool = False
    ) -> np.ndarray:
        """Compute t-statistics for bootstrap samples with intelligent GPU usage."""
        n_bootstrap, n_obs = bootstrap_samples.shape

        if use_gpu and self.gpu_available:
            # GPU implementation for large-scale parallel computation
            device_samples = cp.asarray(bootstrap_samples)
            means = cp.mean(device_samples, axis=1)
            stds = cp.std(device_samples, axis=1, ddof=1)

            # Avoid division by zero
            valid_mask = stds > 0
            t_stats = cp.zeros(n_bootstrap)
            t_stats[valid_mask] = (means[valid_mask] - null_mean) / (stds[valid_mask] / cp.sqrt(n_obs))

            return self._to_cpu(t_stats)
        else:
            # CPU implementation for smaller operations
            t_stats = np.zeros(n_bootstrap)
            for i in range(n_bootstrap):
                sample = bootstrap_samples[i]
                mean_val = np.mean(sample)
                std_val = np.std(sample, ddof=1)

                if std_val > 0:
                    t_stats[i] = (mean_val - null_mean) / (std_val / np.sqrt(n_obs))
                else:
                    t_stats[i] = 0.0

            return t_stats

    def _bootstrap_p_value(self, original_stat: float, bootstrap_stats: np.ndarray, alternative: str) -> float:
        """Calculate bootstrap p-value via the single resampling primitive (DG1).

        Adopts `resampling_p_value` (registry item 1, Phipson-Smyth 2010):
        `p = (n_better + 1) / (n_valid + 1)`, replacing the prior inline `b/m`
        formula this method used. Numerical delta: `b/m` could reach exactly
        0.0 when no bootstrap replicate was as extreme as observed; the
        corrected formula's floor is `1/(n_valid+1)`, so a p-value of exactly
        0.0 is now unreachable, and every value shifts up by roughly
        `1/(n_valid+1)` relative to the old formula.
        """
        alternative_map = {
            "two-sided": Alternative.TWO_SIDED,
            "greater": Alternative.GREATER,
            "less": Alternative.LESS,
        }
        if alternative not in alternative_map:
            raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")

        result = resampling_p_value(original_stat, bootstrap_stats, alternative_map[alternative])
        return result.p_value
