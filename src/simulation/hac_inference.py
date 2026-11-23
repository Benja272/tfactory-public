"""HAC inference: Newey-West standard error, fixed-b critical value, weekly precision-weighted statistic.

Inference is by the fixed-b critical value only; there is no df = n - 1 p-value here. The Newey-West
implementation below is the single one (Bartlett weights, no clipping of a non-positive long-run variance).
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

_FIXED_B_ALPHA = 0.025
_FIXED_B_COEFFICIENTS = (1.9600, 2.9694, 0.4160, -0.5324)  # Kiefer-Vogelsang 2005, Bartlett, 97.5%


class HACInputError(ValueError):
    """An input is outside the domain of the HAC estimator."""


class UnsupportedAlphaError(ValueError):
    """Only the one-sided 0.025 fixed-b critical value is tabulated."""


@dataclass(frozen=True)
class NeweyWestResult:
    """Mean, Newey-West standard error and t statistic of one series."""

    mean: float
    standard_error: float
    t_statistic: float
    lags: int
    n_obs: int


@dataclass(frozen=True)
class WeeklyMeans:
    """Means of valid days per W-SUN week, with the valid-day count of each week."""

    weeks: pd.PeriodIndex
    means: NDArray[np.float64]
    counts: NDArray[np.int64]


@dataclass(frozen=True)
class WeeklyStatistic:
    """Precision-weighted mean over weeks, its weighted deviations ``z`` and the Newey-West t statistic."""

    mean: float
    z: NDArray[np.float64]
    t_statistic: float
    lags: int
    n_weeks: int


def newey_west_se(x: NDArray[np.float64], lags: int) -> NeweyWestResult:
    """Newey-West SE of the mean of ``x`` with Bartlett weights ``1 - k / (lags + 1)``."""
    values = np.asarray(x, dtype=np.float64)
    n = len(values)
    if not np.all(np.isfinite(values)):
        raise HACInputError("series contains non-finite values")
    if lags < 0 or lags >= n:
        raise HACInputError(f"lags must satisfy 0 <= lags < n, got lags={lags}, n={n}")
    mean = float(values.mean())
    u = values - mean
    omega = float(u @ u) / n
    for k in range(1, lags + 1):
        omega += 2.0 * (1.0 - k / (lags + 1)) * float(u[k:] @ u[:-k]) / n
    if omega <= 0.0:
        raise HACInputError("non-positive long-run variance (constant series)")
    se = math.sqrt(omega / n)
    return NeweyWestResult(mean=mean, standard_error=se, t_statistic=mean / se, lags=lags, n_obs=n)


def fixed_b_critical_value(n: int, bandwidth: int, alpha: float) -> float:
    """One-sided 0.025 fixed-b critical value at ``b = bandwidth / n`` (Newey-West(L) uses bandwidth L + 1)."""
    if alpha != _FIXED_B_ALPHA:
        raise UnsupportedAlphaError(f"only alpha={_FIXED_B_ALPHA} is supported, got {alpha}")
    b = bandwidth / n
    if not 0.0 < b <= 1.0:
        raise HACInputError(f"b = bandwidth / n must lie in (0, 1], got {b}")
    c0, c1, c2, c3 = _FIXED_B_COEFFICIENTS
    return c0 + c1 * b + c2 * b**2 + c3 * b**3


def weekly_means(values: NDArray[np.float64], index: pd.DatetimeIndex, valid: NDArray[np.bool_]) -> WeeklyMeans:
    """Mean of the valid days of each W-SUN week. A week with no valid day is dropped, never zeroed."""
    if not len(values) == len(index) == len(valid):
        raise HACInputError("values, index and valid must have the same length")
    mask = np.asarray(valid, dtype=bool)
    kept = pd.Series(np.asarray(values, dtype=np.float64)[mask], index=index[mask].to_period("W-SUN"))
    grouped = kept.groupby(level=0)
    means = grouped.mean()
    return WeeklyMeans(
        weeks=pd.PeriodIndex(means.index),
        means=means.to_numpy(dtype=np.float64),
        counts=grouped.size().to_numpy(dtype=np.int64),
    )


def weekly_precision_weighted_t(weeks: WeeklyMeans, lags: int) -> WeeklyStatistic:
    """``mu = sum(n ybar) / sum(n)``, ``z = n (ybar - mu) / mean(n)``, ``t = mu / NW-SE(z)``."""
    counts = weeks.counts.astype(np.float64)
    if len(counts) == 0 or np.any(counts < 1):
        raise HACInputError("every week must contain at least one valid day")
    mu = float(counts @ weeks.means / counts.sum())
    z = counts * (weeks.means - mu) / counts.mean()
    nw = newey_west_se(z, lags)
    return WeeklyStatistic(mean=mu, z=z, t_statistic=mu / nw.standard_error, lags=lags, n_weeks=len(z))
