"""Calibration assertion primitives.

These primitives are the harness's ground truth. Every one of them is validated
against a closed-form ground truth in ``tests/calibration/test_harness_self_validation.py``
BEFORE it is trusted to judge production code (SC11, implementation condition 3).

Size claims are always expressed as "alpha lies inside the Clopper-Pearson interval
of the observed rejection count", never as an absolute tolerance on the point
estimate (SC2).
"""

from typing import Callable, Tuple

import numpy as np
from scipy import stats

from src.simulation.calibration.report_types import (
    SizeStudyResult,
    StabilityResult,
    UniformityResult,
    Verdict,
    is_asserting_generator,
)


class CalibrationAssertionError(AssertionError):
    """Raised when a calibration primitive detects a genuine miscalibration."""


def clopper_pearson_interval(n_success: int, n_trials: int, confidence: float = 0.999) -> Tuple[float, float]:
    """Exact binomial confidence interval for a proportion (Clopper-Pearson).

    Args:
        n_success: number of "successes" (e.g. rejections) observed
        n_trials: number of trials (e.g. simulation replicates)
        confidence: interval confidence level (default 0.999, i.e. level=0.001)

    Returns:
        (lower_bound, upper_bound), both in [0, 1]
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")
    if not (0 <= n_success <= n_trials):
        raise ValueError("n_success must be between 0 and n_trials")
    if not (0 < confidence < 1):
        raise ValueError("confidence must be in (0, 1)")

    alpha_ci = 1.0 - confidence
    lower = 0.0 if n_success == 0 else stats.beta.ppf(alpha_ci / 2, n_success, n_trials - n_success + 1)
    upper = 1.0 if n_success == n_trials else stats.beta.ppf(1 - alpha_ci / 2, n_success + 1, n_trials - n_success)
    return float(lower), float(upper)


def assert_size_contains_alpha(
    n_reject: int,
    n_sim: int,
    alpha: float,
    generator_id: str,
    method: str,
    seed: int,
    b: int,
    level: float = 0.001,
) -> SizeStudyResult:
    """Assert that alpha lies inside the Clopper-Pearson interval of n_reject/n_sim.

    Honest-null rule (SC8): only N1/N2/N6 (exchangeable by construction) license a
    raised assertion. For N3/N4/N5, this function NEVER raises — it always returns
    a CHARACTERIZED result carrying the measured distortion direction and
    magnitude, because the null itself is not guaranteed exchangeable, so a
    pass/fail label would misrepresent the study.

    Raises:
        CalibrationAssertionError: only when generator_id is an asserting
            generator AND alpha lies outside the measured Clopper-Pearson
            interval. The message reports the measured size, its interval, and
            n_sim (SC2 "Inflated test fails with a measured number").
    """
    if n_sim <= 0:
        raise ValueError("n_sim must be positive")
    if not (0 <= n_reject <= n_sim):
        raise ValueError("n_reject must be between 0 and n_sim")

    measured_size = n_reject / n_sim
    ci_lower, ci_upper = clopper_pearson_interval(n_reject, n_sim, confidence=1.0 - level)
    mc_se = float(np.sqrt(measured_size * (1.0 - measured_size) / n_sim))
    asserted = is_asserting_generator(generator_id)

    if not asserted:
        distortion_ratio = measured_size / alpha if alpha > 0 else float("nan")
        return SizeStudyResult(
            method=method,
            generator_id=generator_id,
            seed=seed,
            n_sim=n_sim,
            b=b,
            alpha=alpha,
            measured_size=measured_size,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            mc_standard_error=mc_se,
            level=level,
            n_reject=n_reject,
            asserted=False,
            verdict=Verdict.CHARACTERIZED,
            distortion_ratio=distortion_ratio,
        )

    contains_alpha = ci_lower <= alpha <= ci_upper
    verdict = Verdict.PASS if contains_alpha else Verdict.FAIL
    result = SizeStudyResult(
        method=method,
        generator_id=generator_id,
        seed=seed,
        n_sim=n_sim,
        b=b,
        alpha=alpha,
        measured_size=measured_size,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        mc_standard_error=mc_se,
        level=level,
        n_reject=n_reject,
        asserted=True,
        verdict=verdict,
    )

    if not contains_alpha:
        raise CalibrationAssertionError(
            f"Size assertion failed for method={method!r} generator={generator_id}: "
            f"measured size={measured_size:.4f} (n_reject={n_reject}/{n_sim}), "
            f"Clopper-Pearson[level={level}] interval=({ci_lower:.4f}, {ci_upper:.4f}) "
            f"excludes alpha={alpha}, n_sim={n_sim}"
        )
    return result


def _anderson_darling_statistic(sorted_unit_values: np.ndarray) -> float:
    """Anderson-Darling statistic against the continuous Uniform(0, 1) CDF."""
    n = len(sorted_unit_values)
    clipped = np.clip(sorted_unit_values, 1e-12, 1.0 - 1e-12)
    i = np.arange(1, n + 1)
    s = np.sum((2 * i - 1) * (np.log(clipped) + np.log(1.0 - clipped[::-1])))
    return float(-n - s / n)


def anderson_darling_uniformity(
    p_values: np.ndarray,
    m: int,
    seed: int,
    method: str = "anderson_darling_uniformity",
    generator_id: str = "N1",
    n_calibration: int = 2000,
    alpha: float = 0.05,
) -> UniformityResult:
    """Test p-value uniformity against the DISCRETE uniform on {1/(m+1), ..., 1}.

    The Anderson-Darling statistic is computed against the continuous Uniform(0,1)
    reference, but its significance is calibrated by SIMULATING the statistic's own
    null distribution from the discrete support {1/(m+1), ..., (m+1)/(m+1)} at the
    same sample size. This is what prevents finite-m discretization from being
    mistaken for miscalibration (SC3).
    """
    p_values = np.asarray(p_values, dtype=float)
    n = len(p_values)
    if n == 0:
        raise ValueError("p_values must be non-empty")
    if m <= 0:
        raise ValueError("m must be positive")

    observed_stat = _anderson_darling_statistic(np.sort(p_values))

    rng = np.random.default_rng(seed)
    support = np.arange(1, m + 2) / (m + 1)
    null_stats = np.empty(n_calibration)
    for i in range(n_calibration):
        sample = rng.choice(support, size=n, replace=True)
        null_stats[i] = _anderson_darling_statistic(np.sort(sample))

    p_value = float((np.sum(null_stats >= observed_stat) + 1) / (n_calibration + 1))
    verdict = Verdict.FAIL if p_value < alpha else Verdict.PASS

    return UniformityResult(
        method=method,
        generator_id=generator_id,
        seed=seed,
        statistic=observed_stat,
        p_value=p_value,
        n=n,
        m=m,
        alpha=alpha,
        n_calibration=n_calibration,
        verdict=verdict,
    )


def assert_stable_n_vs_4n(
    estimator_fn: Callable[[int, int], float],
    n: int,
    seed: int,
    method: str = "n_vs_4n_stability",
    n_repeats: int = 20,
    tolerance_mc_multiplier: float = 3.0,
) -> StabilityResult:
    """Assert an estimator does not move beyond Monte Carlo error between n and 4n.

    ``estimator_fn(n_sim, seed)`` must be a pure function of its two arguments,
    returning one scalar estimate computed over ``n_sim`` simulated paths.
    ``n_repeats`` independent replicates are drawn at n and at 4n (via
    deterministically derived seeds) to build an empirical Monte Carlo standard
    error at each scale, rather than assuming one from the estimator's shape (that
    would be circular for a non-convergent estimator like a raw maximum).

    Raises:
        CalibrationAssertionError: if the difference between the n and 4n means
            exceeds ``tolerance_mc_multiplier`` combined standard errors.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if n_repeats < 2:
        raise ValueError("n_repeats must be >= 2 to estimate a standard error")

    rng = np.random.default_rng(seed)
    repeat_seeds = rng.integers(0, 2**31 - 1, size=n_repeats)

    values_n = np.array([estimator_fn(n, int(s)) for s in repeat_seeds])
    values_4n = np.array([estimator_fn(4 * n, int(s) + 1) for s in repeat_seeds])

    mean_n, se_n = float(np.mean(values_n)), float(np.std(values_n, ddof=1) / np.sqrt(n_repeats))
    mean_4n, se_4n = float(np.mean(values_4n)), float(np.std(values_4n, ddof=1) / np.sqrt(n_repeats))

    combined_se = float(np.sqrt(se_n**2 + se_4n**2))
    diff = abs(mean_4n - mean_n)
    stable = diff <= tolerance_mc_multiplier * combined_se if combined_se > 0 else diff == 0.0

    result = StabilityResult(
        method=method,
        seed=seed,
        n=n,
        n_repeats=n_repeats,
        mean_n=mean_n,
        mean_4n=mean_4n,
        se_n=se_n,
        se_4n=se_4n,
        stable=stable,
        verdict=Verdict.PASS if stable else Verdict.FAIL,
    )

    if not stable:
        raise CalibrationAssertionError(
            f"Stability assertion failed for method={method!r}: estimator is n-dependent — "
            f"mean(n={n})={mean_n:.6f} (se={se_n:.6f}) vs mean(4n={4 * n})={mean_4n:.6f} "
            f"(se={se_4n:.6f}), |diff|={diff:.6f} exceeds "
            f"{tolerance_mc_multiplier}x combined MC error={combined_se:.6f}"
        )
    return result
