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
# Base simulation scale; the study also runs at 4*_N. F7 briefly raised this to
# 2000 only to satisfy an over-tight rank-error guard ((1-p)/2 = 0.025 at p=0.95),
# which rejected _error_for_n_sims(1000) = 0.031. The guard is now the
# derivation-consistent error < 1 - p = 0.05, under which the band [0.919, 0.981]
# is perfectly resolvable, so the study returns to its original scale.
_N = 1000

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
    result = vince_drawdown_risk(
        [_TRADE_RETURNS], quantile_level=_CONFIDENCE, ci_level=_CONFIDENCE, error=error, random_state=seed
    )[0]
    return result.max_dd


def _car_estimator(n_sim: int, seed: int) -> float:
    error = _error_for_n_sims(n_sim)
    result = vince_drawdown_risk(
        [_TRADE_RETURNS], quantile_level=_CONFIDENCE, ci_level=_CONFIDENCE, error=error, random_state=seed
    )[0]
    return result.car


def _ruin_risk_estimator(n_sim: int, seed: int) -> float:
    error = _error_for_n_sims(n_sim)
    result = vince_drawdown_risk(
        [_TRADE_RETURNS], quantile_level=_CONFIDENCE, ci_level=_CONFIDENCE, error=error, random_state=seed
    )[0]
    return result.ruin_risk


def _cagr_estimator(n_sim: int, seed: int) -> float:
    error = _error_for_n_sims(n_sim)
    # F7-c: horizon_bars/periods_per_year now must be supplied explicitly for
    # cagr/rrr to be computed at all (vince_drawdown_risk never infers a horizon
    # from n_trades or n_sims). A fixed, arbitrary window -- decoupled from
    # len(_TRADE_RETURNS) on purpose -- keeps this study's meaning intact: it is
    # still checking stability of the SAME population quantity across n vs 4n.
    result = vince_drawdown_risk(
        [_TRADE_RETURNS],
        quantile_level=_CONFIDENCE,
        ci_level=_CONFIDENCE,
        error=error,
        horizon_bars=252,
        periods_per_year=252,
        random_state=seed,
    )[0]
    return result.cagr


def _rrr_estimator(n_sim: int, seed: int) -> float:
    error = _error_for_n_sims(n_sim)
    result = vince_drawdown_risk(
        [_TRADE_RETURNS],
        quantile_level=_CONFIDENCE,
        ci_level=_CONFIDENCE,
        error=error,
        horizon_bars=252,
        periods_per_year=252,
        random_state=seed,
    )[0]
    return result.rrr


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


def test_cagr_is_stable_n_vs_4n():
    """GREEN after the round-2 CAGR-horizon fix, and again after F7-c.

    Round 2: ``years = n_sims / periods_per_year`` made the annualization
    exponent a function of the simulation budget, so the reported CAGR moved by a
    factor of ~4 between n and 4n — an estimator that changes when you buy more
    precision, which is exactly what SC6 forbids. Its fix used
    ``n_trades / periods_per_year`` instead, stable across n/4n but still not a
    real clock (F7-c). This estimator now supplies a fixed, explicit
    horizon_bars/periods_per_year window, identical at both scales, and only
    Monte Carlo error on the mean final equity remains.
    """
    assert_stable_n_vs_4n(_cagr_estimator, n=_N, seed=_SEED, method="vince_cagr")


def test_rrr_is_stable_n_vs_4n():
    """rrr = cagr / car. car was already stable, so rrr inherited the CAGR
    horizon defect one-for-one and is GREEN only after the same fix.
    """
    assert_stable_n_vs_4n(_rrr_estimator, n=_N, seed=_SEED, method="vince_rrr")


if __name__ == "__main__":
    # Manual RED-evidence probe: run `python tests/calibration/test_p6_stability.py`
    # against the pre-fix production code to observe the raw max(paths) drift.
    try:
        test_max_dd_is_stable_n_vs_4n()
        print("max_dd: STABLE (unexpected before the P6 fix)")
    except CalibrationAssertionError as e:
        print(f"max_dd: UNSTABLE (expected before the P6 fix) -- {e}")


# --- 6.6a: exact order-statistic CI coverage in heavy tails -------------------
#
# The binomial n_sims formula controls RANK precision only; the VALUE half-width
# is err / f(q_p) and therefore collapses or explodes with the tail density
# (T3 study: 0.16x-2.44x of the nominal error). The reported CI must not inherit
# that fragility: it is an EXACT distribution-free order-statistic interval, so
# its coverage must hold at the nominal level even on a Student-t(3) trade
# distribution, where no normal approximation would survive.

_HEAVY_TAIL_TRADES = np.random.default_rng(20260821).standard_t(3, size=40) * 0.02
_REFERENCE_N = 100_000
_COVERAGE_N = 2_000
_COVERAGE_REPLICATES = 300
_CI_LEVEL = 0.95
_MIN_COVERAGE = 0.93


def _path_max_dds(n_sim: int, seed: int) -> np.ndarray:
    """Per-path max-drawdown sample of size ~n_sim from the heavy-tail fixture."""
    result = vince_drawdown_risk(
        [_HEAVY_TAIL_TRADES],
        quantile_level=0.95,
        ci_level=_CI_LEVEL,
        error=_error_for_n_sims(n_sim),
        random_state=seed,
    )[0]
    return result.path_max_dds_distribution


def test_order_statistic_ci_covers_the_heavy_tail_reference_quantiles():
    """Coverage of the exact CI for CAR p95 and max_dd p99 against a large-n
    reference quantile, on Student-t(3) trade returns.

    Reference truth = the quantile of a 100k-path run. Its p99 rank SE is
    sqrt(0.99*0.01/1e5) ~ 3.1e-4, against a nominal CI width at n=2000 of
    ~2*z*sqrt(0.99*0.01/2000) ~ 8.7e-3 -- a factor of ~28, i.e. about 1.5 orders
    of magnitude, not two. Coverage is then measured over 300 independent
    2000-path replicates and must clear 0.93 for BOTH reported quantiles
    (nominal 0.95; the construction is conservative, so the observed rate sits at
    or above nominal up to binomial noise).
    """
    reference_paths = _path_max_dds(_REFERENCE_N, seed=_SEED)
    reference_car = float(np.quantile(reference_paths, 0.95))
    reference_max_dd = float(np.quantile(reference_paths, 0.99))

    car_hits = 0
    max_dd_hits = 0
    for replicate in range(_COVERAGE_REPLICATES):
        result = vince_drawdown_risk(
            [_HEAVY_TAIL_TRADES],
            quantile_level=0.95,
            ci_level=_CI_LEVEL,
            error=_error_for_n_sims(_COVERAGE_N),
            random_state=_SEED + 1 + replicate,
        )[0]
        if result.car_ci_lower <= reference_car <= result.car_ci_upper:
            car_hits += 1
        if result.max_dd_ci_lower <= reference_max_dd <= result.max_dd_ci_upper:
            max_dd_hits += 1

    car_coverage = car_hits / _COVERAGE_REPLICATES
    max_dd_coverage = max_dd_hits / _COVERAGE_REPLICATES

    assert car_coverage >= _MIN_COVERAGE, (
        f"CAR p95 order-statistic CI covered the reference quantile "
        f"{car_hits}/{_COVERAGE_REPLICATES} = {car_coverage:.3f} < {_MIN_COVERAGE} "
        f"(nominal {_CI_LEVEL}) on Student-t(3) trades"
    )
    assert max_dd_coverage >= _MIN_COVERAGE, (
        f"max_dd p99 order-statistic CI covered the reference quantile "
        f"{max_dd_hits}/{_COVERAGE_REPLICATES} = {max_dd_coverage:.3f} < {_MIN_COVERAGE} "
        f"(nominal {_CI_LEVEL}) on Student-t(3) trades"
    )
