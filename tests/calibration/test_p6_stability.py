"""P6 calibration study: Layer 5 (position sizing) estimator stability under n vs 4n.

DG12/SC6: every reported Layer 5 number must be stable within Monte Carlo error
between n and 4n simulated paths. A raw ``max(paths)`` estimator is a non-convergent
order statistic — its expectation keeps drifting upward as n grows — so it MUST fail
this study before the p99-quantile fix (registry item 4b); car (a fixed-quantile
order statistic) and ruin_risk (a proportion) MUST pass it after the fix.

See ``openspec/changes/statistical-calibration-audit/tasks.md`` 6.2, 6.9.
"""

import numpy as np
import pytest
from scipy.stats import norm

from src.core.position_sizing import vince_drawdown_risk
from src.simulation.calibration.assertions import CalibrationAssertionError, assert_stable_n_vs_4n

pytestmark = pytest.mark.calibration_deep

_SEED = 20260819
_CONFIDENCE = 0.95
_N = 1000  # base simulation scale; the study also runs at 4*_N = 4000

# Fixed per-trade log-return fixture — deliberately NOT regenerated inside the
# estimator functions, since assert_stable_n_vs_4n requires estimator_fn to be a
# pure function of (n_sim, seed) only.
_TRADE_RETURNS = np.random.default_rng(1).normal(-0.0015, 0.025, 50)


def _error_for_n_sims(n_sim: int) -> float:
    """Invert the (dominant, p=0.5) proportion formula to target n_sim paths.

    n_sims = int((z/error)^2 * 0.5 * (1-0.5)) => error = z / (2 * sqrt(n_sims)).
    At confidence=0.95 the ruin_risk target (p=0.5) always dominates the CAR
    target (p=confidence, since p*(1-p) is maximized at p=0.5), so this hits the
    actual simulation count used, both before and after the P6 fix.
    """
    z = norm.ppf(1 - (1 - _CONFIDENCE) / 2)
    return z / (2 * np.sqrt(n_sim))


def _max_dd_estimator(n_sim: int, seed: int) -> float:
    error = _error_for_n_sims(n_sim)
    result = vince_drawdown_risk([_TRADE_RETURNS], confidence=_CONFIDENCE, error=error, random_state=seed)[0]
    return result.max_dd


def _car_estimator(n_sim: int, seed: int) -> float:
    error = _error_for_n_sims(n_sim)
    result = vince_drawdown_risk([_TRADE_RETURNS], confidence=_CONFIDENCE, error=error, random_state=seed)[0]
    return result.car


def _ruin_risk_estimator(n_sim: int, seed: int) -> float:
    error = _error_for_n_sims(n_sim)
    result = vince_drawdown_risk([_TRADE_RETURNS], confidence=_CONFIDENCE, error=error, random_state=seed)[0]
    return result.ruin_risk


def test_max_dd_is_stable_n_vs_4n():
    """GREEN only after 6.5: max_dd (p99 quantile) must not drift between n and 4n.

    Before the fix, max_dd is the raw max(paths) — a non-convergent order
    statistic whose mean keeps rising with n — and this assertion FAILS.
    """
    assert_stable_n_vs_4n(_max_dd_estimator, n=_N, seed=_SEED, method="vince_max_dd_p99")


def test_car_is_stable_n_vs_4n():
    """CAR (the confidence-quantile of path_max_dds) is already quantile-based
    and must be stable regardless of the P6 fix.
    """
    assert_stable_n_vs_4n(_car_estimator, n=_N, seed=_SEED, method="vince_car")


def test_ruin_risk_is_stable_n_vs_4n():
    """ruin_risk is a proportion estimator and must be stable regardless of the
    P6 fix.
    """
    assert_stable_n_vs_4n(_ruin_risk_estimator, n=_N, seed=_SEED, method="vince_ruin_risk")


if __name__ == "__main__":
    # Manual RED-evidence probe: run `python tests/calibration/test_p6_stability.py`
    # against the pre-fix production code to observe the raw max(paths) drift.
    try:
        test_max_dd_is_stable_n_vs_4n()
        print("max_dd: STABLE (unexpected before the P6 fix)")
    except CalibrationAssertionError as e:
        print(f"max_dd: UNSTABLE (expected before the P6 fix) -- {e}")
