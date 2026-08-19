"""P2 calibration study: resampling_p_value size + uniformity under N1/N2.

Under an exchangeable null (observed and null_stats drawn from the same
distribution), the GREATER-alternative p-value must be uniform on the
discrete support {1/(B+1), ..., 1} and its empirical rejection rate at
alpha must contain alpha in its Clopper-Pearson interval (DG1, SC3).

See ``openspec/changes/statistical-calibration-audit/tasks.md`` 2.6, 2.13.
"""

import numpy as np
import pytest

from src.simulation.calibration.assertions import anderson_darling_uniformity, assert_size_contains_alpha
from src.simulation.calibration.null_generators import N1IIDGaussian, N2IIDStudentT
from src.simulation.calibration.tiers import CALIBRATION_FAST
from src.simulation.resampling import Alternative, resampling_p_value

pytestmark = pytest.mark.calibration_fast

_SEED = 20260819


@pytest.mark.parametrize(
    "generator_id,generator",
    [("N1", N1IIDGaussian()), ("N2", N2IIDStudentT())],
)
def test_resampling_p_value_size_and_uniformity(generator_id, generator):
    b = CALIBRATION_FAST.b
    n_sim = CALIBRATION_FAST.n_sim
    alpha = CALIBRATION_FAST.alpha

    p_values = np.empty(n_sim)
    p_mins = np.empty(n_sim)
    for i in range(n_sim):
        # b+1 exchangeable draws per replicate: column 0 is "observed", the
        # rest are the null. All drawn from the SAME generator/params, so
        # under H0 the GREATER p-value is exactly uniform on its discrete
        # support.
        draw = generator.generate(n_obs=1, n_series=b + 1, seed=_SEED + i).values[0]
        observed, null_stats = draw[0], draw[1:]
        result = resampling_p_value(observed, null_stats, Alternative.GREATER)
        p_values[i] = result.p_value
        p_mins[i] = result.p_min

    # p_min is stable at 1/(B+1) here since every replicate has all B valid draws.
    np.testing.assert_allclose(p_mins, 1.0 / (b + 1))

    n_reject = int(np.sum(p_values <= alpha))
    assert_size_contains_alpha(
        n_reject=n_reject,
        n_sim=n_sim,
        alpha=alpha,
        generator_id=generator_id,
        method="resampling_p_value",
        seed=_SEED,
        b=b,
    )
    anderson_darling_uniformity(p_values, m=b, seed=_SEED, method="resampling_p_value", generator_id=generator_id)


def test_p_min_rises_as_replicates_fail():
    """Phase-gate demonstration (2.13): p_min = 1/(n_valid+1) rises monotonically
    as more replicates are marked failed (non-finite), independent of alpha/B.
    """
    rng = np.random.default_rng(_SEED)
    full_null = rng.normal(0.0, 0.01, size=99)
    observed = 0.0

    p_mins = []
    for n_failed in (0, 20, 50, 80, 98):
        null_stats = full_null.copy()
        null_stats[:n_failed] = np.nan
        result = resampling_p_value(observed, null_stats, Alternative.GREATER)
        p_mins.append(result.p_min)

    assert p_mins == sorted(p_mins)  # monotonically non-decreasing as failures increase
    assert p_mins[0] < p_mins[-1]
