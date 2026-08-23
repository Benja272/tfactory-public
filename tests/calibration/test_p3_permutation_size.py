"""P3 calibration study: resampling p-value size under N3/N4, before/after the
adoption of `resampling_p_value` in `bootstrap_engine.py` (task 3.9, registry
item 1). N3 (GARCH) and N4 (AR(1)) carry genuine model/serial dependence, so
the honest-null rule (SC8) forbids a pass/fail size assertion here — the
result is always CHARACTERIZED, never asserted.

See ``openspec/changes/statistical-calibration-audit/tasks.md`` 3.6, 3.13.
"""

import numpy as np
import pytest

from src.simulation.calibration.assertions import assert_size_contains_alpha
from src.simulation.calibration.null_generators import N4AR1, N3GarchT
from src.simulation.calibration.report_types import Verdict
from src.simulation.calibration.tiers import CALIBRATION_FAST
from src.simulation.resampling import Alternative, resampling_p_value

pytestmark = pytest.mark.calibration_fast

_SEED = 20260819


def _before_p_value(observed: float, null_stats: np.ndarray) -> float:
    """The formula `bootstrap_engine._bootstrap_p_value` used BEFORE task 3.9
    (registry item 1): plain `b/m`, no Phipson-Smyth +1 correction. This is a
    reference computation only — production now delegates to
    `resampling_p_value` exclusively (DG1); this function exists so the
    calibration study can characterize the delta the correction produces.
    """
    return float(np.mean(np.abs(null_stats) >= np.abs(observed)))


@pytest.mark.parametrize(
    "generator_id,generator",
    [("N3", N3GarchT()), ("N4", N4AR1())],
)
def test_resampling_p_value_size_before_after_n3_n4(generator_id, generator):
    """DG9/SC8: characterize (never assert) the +1-correction's effect on
    measured size under both model- and serially-dependent nulls.
    """
    b = CALIBRATION_FAST.b
    n_sim = CALIBRATION_FAST.n_sim
    alpha = CALIBRATION_FAST.alpha

    before_p = np.empty(n_sim)
    after_p = np.empty(n_sim)
    for i in range(n_sim):
        # n_obs=1 (P2's pattern): keeps the GARCH generator's burn-in cheap
        # while still exercising the full N3/N4 dependence structure across
        # the b+1 exchangeable columns drawn per replicate.
        draw = generator.generate(n_obs=1, n_series=b + 1, seed=_SEED + i).values[0]
        observed, null_stats = draw[0], draw[1:]
        before_p[i] = _before_p_value(observed, null_stats)
        after_p[i] = resampling_p_value(observed, null_stats, Alternative.TWO_SIDED).p_value

    before_reject = int(np.sum(before_p <= alpha))
    after_reject = int(np.sum(after_p <= alpha))

    before_result = assert_size_contains_alpha(
        n_reject=before_reject,
        n_sim=n_sim,
        alpha=alpha,
        generator_id=generator_id,
        method="bootstrap_p_value_before_3_9",
        seed=_SEED,
        b=b,
    )
    after_result = assert_size_contains_alpha(
        n_reject=after_reject,
        n_sim=n_sim,
        alpha=alpha,
        generator_id=generator_id,
        method="bootstrap_p_value_after_3_9",
        seed=_SEED,
        b=b,
    )

    # Honest-null rule (SC8): N3/N4 are never asserted, only characterized.
    assert before_result.verdict is Verdict.CHARACTERIZED
    assert after_result.verdict is Verdict.CHARACTERIZED
    assert before_result.asserted is False
    assert after_result.asserted is False
    assert before_result.distortion_ratio is not None
    assert after_result.distortion_ratio is not None

    # The +1 correction makes p=0.0 structurally unreachable: after_p's floor
    # is 1/(b+1), strictly above 0, unlike before_p which CAN be exactly 0.0
    # when no null replicate is as extreme as observed.
    assert np.min(after_p) >= 1.0 / (b + 1)
    assert np.any(before_p == 0.0) or np.min(before_p) < np.min(after_p)
