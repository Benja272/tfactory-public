"""SC12 calibration: `TIME_ALIGNED_JOINT` empirical size + `INDEPENDENT_PER_ASSET`
anti-conservative failure, MEASURED through the REAL portfolio permutation
machinery (`generate_portfolio_permutation_batch`), not asserted by principle.

Blocking gate (design §5): no scanner strategy runs through a scheme whose
size was never measured. N6 is exchangeable by construction (honest-null
rule) and licenses a size ASSERTION for `TIME_ALIGNED_JOINT`.

Statistic choice — portfolio MAX DRAWDOWN on `ALL_BARS` only, never pooled
TOTAL RETURN: per-asset buy-and-hold total return telescopes to
`Close[-1] - Close[0]`, which is an exact sum over a full index bijection and
is therefore INVARIANT under any bar permutation, single-asset or portfolio
(a well-known Masters-style-test degeneracy, verified empirically while
authoring this study — std across 99 `TIME_ALIGNED_JOINT` null replicates was
~1e-18, i.e. floating-point roundoff, not sampling variance). Max drawdown IS
genuinely path/order-dependent and is the statistic this study measures.

Marked `slow` in addition to `calibration_fast` so it stays out of the
pre-commit `-m fast` set (its own focused command is
`pytest tests/unit/test_panel_calibration_size.py -m calibration_fast`, per
the Slice 1 work unit) while still being CI-budgeted (<60s).
"""

import numpy as np
import pytest

from src.simulation.calibration.assertions import assert_size_contains_alpha, clopper_pearson_interval
from src.simulation.calibration.null_generators import n6_asset_panel
from src.simulation.calibration.panel_adapter import N6PanelOHLCAdapter
from src.simulation.calibration.report_types import Verdict
from src.simulation.calibration.tiers import CALIBRATION_FAST
from src.simulation.monte_carlo_engine import MonteCarloEngine
from src.simulation.permutation_scheme import PermutationScheme

pytestmark = [pytest.mark.calibration_fast, pytest.mark.slow]

_SEED = 20260904
_N_ASSETS = 5
_N_OBS = 25  # short window (fast tier, design §5: "short windows only")


def _portfolio_log_returns(universe) -> np.ndarray:
    """Equal-weight ALL_BARS aggregate (design §4): `log(1 + mean_i(exp(r_i,t)-1))`.

    Test-local reimplementation — the production aggregator
    (`PortfolioReturnSeriesProducer.from_panel`) is Slice 2's exclusive file,
    so this calibration study (Slice 1) computes it independently rather than
    reaching across the slice boundary. Both `universe` (the adapter's
    directly-log-space output) and every permuted replicate are ALWAYS
    log-space `MultiMarketOHLC`, so `Close` is already a log price here.
    """
    per_asset_log_returns = np.stack([np.diff(market.data["Close"].values) for market in universe.markets])
    portfolio_simple = np.expm1(per_asset_log_returns).mean(axis=0)
    return np.log1p(portfolio_simple)


def _max_drawdown_stat(log_returns: np.ndarray) -> float:
    cum = np.cumsum(log_returns)
    running_max = np.maximum.accumulate(cum)
    return float(np.max(running_max - cum))


def _one_sided_high_permutation_p_value(observed: float, null_stats: np.ndarray) -> float:
    """Reject when OBSERVED drawdown is unusually severe vs. the null
    (Phipson & Smyth +1 correction, matching `MonteCarloEngine`'s own
    `_calculate_permutation_p_value` convention).
    """
    n_better = np.sum(null_stats >= observed)
    return float((n_better + 1) / (len(null_stats) + 1))


def _measure_rejection_rate(rho: float, scheme: PermutationScheme, justification=None) -> int:
    """Runs `n_sim` independent no-edge panels through the REAL portfolio
    permutation machinery, each producing one permutation p-value on
    portfolio max drawdown. Returns the number of `n_sim` replicates
    rejected at `CALIBRATION_FAST.alpha`.
    """
    adapter = N6PanelOHLCAdapter()
    engine = MonteCarloEngine(use_gpu=False)
    n_reject = 0

    for i in range(CALIBRATION_FAST.n_sim):
        sample = n6_asset_panel(rho=rho, n_assets=_N_ASSETS, n_obs=_N_OBS, seed=_SEED + i)
        universe = adapter.build(sample)

        observed_stat = _max_drawdown_stat(_portfolio_log_returns(universe))
        batch = engine.generate_portfolio_permutation_batch(
            universe,
            n_permutations=CALIBRATION_FAST.b,
            scheme=scheme,
            seed=_SEED + i,
            independent_per_asset_justification=justification,
        )
        null_stats = np.array([_max_drawdown_stat(_portfolio_log_returns(replicate)) for replicate in batch.replicates])

        p_value = _one_sided_high_permutation_p_value(observed_stat, null_stats)
        if p_value <= CALIBRATION_FAST.alpha:
            n_reject += 1

    return n_reject


class TestTimeAlignedJointSize:
    """SC12: TIME_ALIGNED_JOINT holds nominal size on a correlated no-edge panel."""

    def test_holds_nominal_size_at_rho_0_5(self):
        n_reject = _measure_rejection_rate(rho=0.5, scheme=PermutationScheme.TIME_ALIGNED_JOINT)

        result = assert_size_contains_alpha(
            n_reject=n_reject,
            n_sim=CALIBRATION_FAST.n_sim,
            alpha=CALIBRATION_FAST.alpha,
            generator_id="N6",
            method="portfolio_time_aligned_joint_max_drawdown",
            seed=_SEED,
            b=CALIBRATION_FAST.b,
        )

        assert result.asserted is True
        assert result.verdict is Verdict.PASS


class TestIndependentPerAssetFailure:
    """SC12: INDEPENDENT_PER_ASSET's anti-conservative bias, MEASURED (never
    asserted by principle) on a scale-dependent statistic at rho=0.9.

    Sharpe is deliberately EXCLUDED from this measurement: it is first-order
    robust to decorrelation (a ratio of mean to standard deviation of the SAME
    aggregate series), so it would validate the wrong scheme — a scheme that
    destroys the true cross-asset correlation can still show a roughly
    unchanged Sharpe on the permuted null while still corrupting scale-
    dependent statistics like drawdown. Portfolio max drawdown (`ALL_BARS`) is
    used instead because it is exactly the statistic decorrelation distorts:
    breaking the true rho=0.9 co-movement makes the independent null
    "artificially diversified" (shallower drawdowns), so the true correlated
    panel's drawdown looks unusually severe far more often than alpha allows.
    """

    def test_measured_rejection_rate_falls_outside_cp_interval_on_max_drawdown(self):
        n_reject = _measure_rejection_rate(
            rho=0.9,
            scheme=PermutationScheme.INDEPENDENT_PER_ASSET,
            justification="calibration-only: measuring the anti-conservative failure this scheme is NOT valid for",
        )

        ci_lower, ci_upper = clopper_pearson_interval(n_reject, CALIBRATION_FAST.n_sim, confidence=0.999)

        assert not (ci_lower <= CALIBRATION_FAST.alpha <= ci_upper)
        # "On the high side": the WHOLE interval sits above alpha, not merely
        # excludes it — the anti-conservative direction the design predicts.
        assert ci_lower > CALIBRATION_FAST.alpha
