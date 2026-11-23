"""Size study of the fixed-b weekly statistic under an IID Gaussian null (N1).

With equal week counts the weekly statistic is the Newey-West(4) t of the week means. It is compared with the
one-sided 0.025 fixed-b critical value at ``bandwidth = 5``. The study asserts that nominal alpha lies inside the
Clopper-Pearson interval of the measured rejection rate. ``b=0`` below counts resamples, and none are used.
"""

import numpy as np
import pandas as pd
import pytest

from src.simulation.calibration.assertions import assert_size_contains_alpha
from src.simulation.calibration.null_generators import N1IIDGaussian
from src.simulation.hac_inference import WeeklyMeans, fixed_b_critical_value, weekly_precision_weighted_t

pytestmark = pytest.mark.calibration_fast

_SEED = 20261123
_ALPHA = 0.025
_LAGS = 4
_N_SIM = 20_000
_DAYS_PER_WEEK = 5


@pytest.mark.parametrize("n_weeks", [25, 44])
def test_fixed_b_weekly_statistic_size_contains_alpha(n_weeks):
    draws = N1IIDGaussian().generate(n_obs=_N_SIM, n_series=n_weeks, seed=_SEED + n_weeks).values
    weeks = pd.period_range("2026-01-05", periods=n_weeks, freq="W-SUN")
    counts = np.full(n_weeks, _DAYS_PER_WEEK, dtype=np.int64)
    critical = fixed_b_critical_value(n_weeks, _LAGS + 1, _ALPHA)

    n_reject = sum(
        weekly_precision_weighted_t(WeeklyMeans(weeks=weeks, means=row, counts=counts), _LAGS).t_statistic > critical
        for row in draws
    )

    assert_size_contains_alpha(
        n_reject=int(n_reject),
        n_sim=_N_SIM,
        alpha=_ALPHA,
        generator_id="N1",
        method=f"fixed_b_weekly_t_n{n_weeks}",
        seed=_SEED,
        b=0,
    )
