"""SC12 calibration: `TIME_ALIGNED_JOINT` empirical size + `INDEPENDENT_PER_ASSET`
anti-conservative failure, MEASURED through the REAL portfolio permutation
machinery (`generate_portfolio_permutation_batch`), not asserted by principle.

Blocking gate (design §5): no scanner strategy runs through a scheme whose
size was never measured. N6 is exchangeable by construction (honest-null
rule) and licenses a size ASSERTION for `TIME_ALIGNED_JOINT`.

Statistic choice — TWO statistics are measured, never asserted by principle:

1. Portfolio MAX DRAWDOWN on `ALL_BARS` — the PRIMARY discriminator, genuinely
   path/order-dependent under any scheme. Used for both the `TIME_ALIGNED_JOINT`
   size assertion (rho=0.5) and `INDEPENDENT_PER_ASSET`'s anti-conservative
   failure (rho=0.9, high side).

2. The pooled `ALL_BARS` NONLINEAR aggregate's TOTAL RETURN
   (`log1p(mean_i(expm1(r_i,t)))` summed over bars, `_total_return_stat`) —
   design §5's SECOND `INDEPENDENT_PER_ASSET` failure statistic, corrected in
   JD round 1 after a false generalization from the per-asset case (see below).

   This is NOT the same claim as per-asset buy-and-hold total return: per-asset
   total return telescopes to `Close[-1] - Close[0]`, an exact sum over a full
   index bijection, and is therefore genuinely INVARIANT under ANY bar
   permutation (single-asset or portfolio; measured null std ~1e-18, float
   roundoff — a well-known Masters-style-test degeneracy). The POOLED
   aggregate is NONLINEAR across assets and is genuinely NOT invariant in
   general: under `TIME_ALIGNED_JOINT`'s two INDEPENDENT Fisher-Yates passes
   (DG10 — gap and intrabar drawn separately), a permuted bar pairs
   `gap[g(t)]` with `close[c(t)]` from DIFFERENT source days, a bar-pairing
   that never existed in the original panel, breaking the per-bar aggregate
   multiset. On a small panel WITH real (nonzero) gap structure this is
   measured directly (`TestPooledTotalReturnIsNotInvariant`, null std orders
   of magnitude above roundoff; Judge B's 2-bar/2-asset counter-example moved
   it by 1.13e-4).

   IMPORTANT CAVEAT specific to THIS study: `N6PanelOHLCAdapter` builds every
   panel with ZERO gap by construction (`open = previous close` exactly — its
   own docstring). Permuting an all-zero gap array is inert, so for THIS
   adapter `TIME_ALIGNED_JOINT`'s two independent passes collapse to one
   effective shared permutation and the pooled statistic is ALSO degenerate
   here (measured null std ~1e-18, matching the per-asset case) — it is
   therefore NOT added to the `TIME_ALIGNED_JOINT` size test, only to the
   `INDEPENDENT_PER_ASSET` failure study. Under `INDEPENDENT_PER_ASSET`, each
   asset draws its OWN separate permutation, so the cross-asset pairing at
   each bar is broken even with zero gap, and the pooled statistic IS
   non-degenerate there (measured null std ~5.8e-5 at rho=0.9). Its measured
   failure direction is the LOW side, not the high side drawdown fails on:
   decorrelating assets artificially diversifies the pooled nonlinear
   aggregate (a Jensen-inequality effect on `log1p(mean_i(expm1(.)))`),
   pushing the null distribution ABOVE the true correlated panel's observed
   total return rather than below it. Measured at rho=0.9, `CALIBRATION_FAST`
   (200 sims, B=99): 200/200 replicates rejected on the low side (CP interval
   entirely above alpha), 0/200 on the high side (CP interval entirely below
   alpha) — reported honestly rather than forcing the high-side direction
   originally assumed.

`DG21` (a strategy-RETURN statistic, as opposed to buy-and-hold) remains a
THIRD, OPEN question deferred to Slice 3's gate — it needs an actual strategy
signal, which this Slice-1-only calibration study does not have.

Marked `slow` in addition to `calibration_fast` so it stays out of the
pre-commit `-m fast` set (its own focused command is
`pytest tests/unit/test_panel_calibration_size.py -m calibration_fast`, per
the Slice 1 work unit) while still being CI-budgeted (<60s).
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import MultiMarketOHLC, create_ohlc_data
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


def _total_return_stat(log_returns: np.ndarray) -> float:
    return float(np.sum(log_returns))


def _one_sided_high_permutation_p_value(observed: float, null_stats: np.ndarray) -> float:
    """Reject when OBSERVED is unusually HIGH (severe) vs. the null
    (Phipson & Smyth +1 correction, matching `MonteCarloEngine`'s own
    `_calculate_permutation_p_value` convention). Used for drawdown.
    """
    n_better = np.sum(null_stats >= observed)
    return float((n_better + 1) / (len(null_stats) + 1))


def _one_sided_low_permutation_p_value(observed: float, null_stats: np.ndarray) -> float:
    """Reject when OBSERVED is unusually LOW vs. the null. Used for pooled
    total return: `INDEPENDENT_PER_ASSET`'s measured failure on this
    statistic is in the LOW tail, not the high tail (see module docstring —
    decorrelation artificially diversifies the pooled nonlinear aggregate,
    pushing its null distribution ABOVE the true correlated observed value).
    """
    n_better = np.sum(null_stats <= observed)
    return float((n_better + 1) / (len(null_stats) + 1))


def _build_small_multi_asset_universe(symbols, n_bars=20, seed=3) -> MultiMarketOHLC:
    """Small panel with REAL (nonzero) gap structure — UNLIKE
    `N6PanelOHLCAdapter`'s deliberately zero-gap synthetic panel — used only to
    measure whether the pooled ALL_BARS aggregate is invariant under
    permutation in general, independent of this calibration study's own
    zero-gap panel-construction choice (see module docstring's caveat).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="D")
    markets = []
    for symbol in symbols:
        returns = rng.normal(0.0005, 0.01, n_bars)
        closes = 100.0 * np.cumprod(1 + returns)
        opens = closes * np.exp(rng.normal(0, 0.005, n_bars))  # real nonzero gap
        highs = np.maximum(opens, closes) * np.exp(rng.exponential(0.002, n_bars))
        lows = np.minimum(opens, closes) * np.exp(-rng.exponential(0.002, n_bars))
        df = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes}, index=dates)
        markets.append(create_ohlc_data(df, symbol, "1d", log_space=False))
    return MultiMarketOHLC(markets)


class TestPooledTotalReturnIsNotInvariant:
    """Corrects a prior FALSE generalization: per-asset buy-and-hold total
    return telescopes and is invariant under any permutation, but that does
    NOT extend to the pooled NONLINEAR `ALL_BARS` aggregate (design §4/§5,
    JD round 1 fix). MEASURED, not assumed — RED-first: this test would FAIL
    if the old (false) "pooled total return is also degenerate" claim were
    literally true, and PASSES because it is not, on a panel with real gap
    structure (Judge B's counter-example, generalized to a small panel run
    through the actual `generate_portfolio_permutation_batch` machinery).
    """

    def test_pooled_total_return_null_spread_exceeds_float_roundoff(self):
        universe = _build_small_multi_asset_universe(["AAA", "BBB", "CCC"])
        engine = MonteCarloEngine(use_gpu=False)

        batch = engine.generate_portfolio_permutation_batch(
            universe, n_permutations=99, scheme=PermutationScheme.TIME_ALIGNED_JOINT, seed=321
        )
        null_total_returns = np.array(
            [_total_return_stat(_portfolio_log_returns(replicate)) for replicate in batch.replicates]
        )

        # Orders of magnitude above float roundoff (~1e-18, the per-asset
        # linear statistic's degenerate spread) — this IS sampling variance.
        assert null_total_returns.std() > 1e-10


def _measure_rejection_rate(rho: float, scheme: PermutationScheme, justification=None) -> int:
    """Runs `n_sim` independent no-edge panels through the REAL portfolio
    permutation machinery, each producing one permutation p-value on
    portfolio max drawdown ONLY. Returns the number of `n_sim` replicates
    rejected at `CALIBRATION_FAST.alpha`.

    Kept separate from `_measure_rejection_rates` (plural, below) rather than
    always paying for the total-return statistic too: `TestTimeAlignedJointSize`
    never uses total return (module docstring's zero-gap caveat — it is
    degenerate there), and computing it anyway measurably pushed this single
    study from ~51s to ~65s, over the `CALIBRATION_FAST.max_wall_clock_seconds`
    (60s) budget, for a statistic that adds no information to that test.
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

        if _one_sided_high_permutation_p_value(observed_stat, null_stats) <= CALIBRATION_FAST.alpha:
            n_reject += 1

    return n_reject


class _RejectionCounts(NamedTuple):
    """Rejection counts for both measured statistics, from ONE shared pass
    over `n_sim` replicates and their `B` permutation nulls each (design §5's
    "compute both statistics per replicate, minimal extra cost" — no extra
    permutation draws, just an extra `np.sum` per replicate). Used only by
    `TestIndependentPerAssetFailure`, the one study that needs both.
    """

    drawdown: int
    total_return: int


def _measure_rejection_rates(rho: float, scheme: PermutationScheme, justification=None) -> _RejectionCounts:
    """Runs `n_sim` independent no-edge panels through the REAL portfolio
    permutation machinery, each producing one permutation p-value on
    portfolio max drawdown AND one on pooled `ALL_BARS` total return, from the
    SAME replicates. Returns the number of `n_sim` replicates rejected at
    `CALIBRATION_FAST.alpha`, per statistic.
    """
    adapter = N6PanelOHLCAdapter()
    engine = MonteCarloEngine(use_gpu=False)
    n_reject_drawdown = 0
    n_reject_total_return = 0

    for i in range(CALIBRATION_FAST.n_sim):
        sample = n6_asset_panel(rho=rho, n_assets=_N_ASSETS, n_obs=_N_OBS, seed=_SEED + i)
        universe = adapter.build(sample)

        pooled_observed = _portfolio_log_returns(universe)
        observed_drawdown = _max_drawdown_stat(pooled_observed)
        observed_total_return = _total_return_stat(pooled_observed)

        batch = engine.generate_portfolio_permutation_batch(
            universe,
            n_permutations=CALIBRATION_FAST.b,
            scheme=scheme,
            seed=_SEED + i,
            independent_per_asset_justification=justification,
        )
        pooled_null = [_portfolio_log_returns(replicate) for replicate in batch.replicates]
        null_drawdowns = np.array([_max_drawdown_stat(r) for r in pooled_null])
        null_total_returns = np.array([_total_return_stat(r) for r in pooled_null])

        if _one_sided_high_permutation_p_value(observed_drawdown, null_drawdowns) <= CALIBRATION_FAST.alpha:
            n_reject_drawdown += 1
        if _one_sided_low_permutation_p_value(observed_total_return, null_total_returns) <= CALIBRATION_FAST.alpha:
            n_reject_total_return += 1

    return _RejectionCounts(drawdown=n_reject_drawdown, total_return=n_reject_total_return)


class TestTimeAlignedJointSize:
    """SC12: TIME_ALIGNED_JOINT holds nominal size on a correlated no-edge panel.

    Drawdown only — pooled total return is degenerate under `TIME_ALIGNED_JOINT`
    for THIS study's zero-gap `N6PanelOHLCAdapter` panel (module docstring's
    caveat), so it carries no size information here.
    """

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
    asserted by principle) on TWO scale-dependent statistics at rho=0.9, from
    the SAME replicates (design §5).

    Sharpe is deliberately EXCLUDED from this measurement: it is first-order
    robust to decorrelation (a ratio of mean to standard deviation of the SAME
    aggregate series), so it would validate the wrong scheme — a scheme that
    destroys the true cross-asset correlation can still show a roughly
    unchanged Sharpe on the permuted null while still corrupting scale-
    dependent statistics like drawdown and pooled total return.

    Portfolio max drawdown (`ALL_BARS`) is the PRIMARY discriminator: breaking
    the true rho=0.9 co-movement makes the independent null "artificially
    diversified" (shallower drawdowns), so the true correlated panel's
    drawdown looks unusually severe (HIGH side) far more often than alpha
    allows.

    Pooled `ALL_BARS` total return is the SECOND statistic (module docstring
    has the full derivation). Its failure direction is the LOW side, not
    drawdown's high side: the same artificial diversification pushes the
    pooled nonlinear aggregate's null distribution ABOVE the true correlated
    panel's observed total return (a Jensen-inequality effect), so the
    observed value looks unusually LOW far more often than alpha allows.
    """

    def test_measured_rejection_rates_fall_outside_cp_interval_on_both_statistics(self):
        counts = _measure_rejection_rates(
            rho=0.9,
            scheme=PermutationScheme.INDEPENDENT_PER_ASSET,
            justification="calibration-only: measuring the anti-conservative failure this scheme is NOT valid for",
        )

        dd_lower, dd_upper = clopper_pearson_interval(counts.drawdown, CALIBRATION_FAST.n_sim, confidence=0.999)
        assert not (dd_lower <= CALIBRATION_FAST.alpha <= dd_upper)
        # "On the high side": the WHOLE interval sits above alpha, not merely
        # excludes it — the anti-conservative direction the design predicts.
        assert dd_lower > CALIBRATION_FAST.alpha

        tr_lower, tr_upper = clopper_pearson_interval(counts.total_return, CALIBRATION_FAST.n_sim, confidence=0.999)
        assert not (tr_lower <= CALIBRATION_FAST.alpha <= tr_upper)
        # "On the low side" (see class docstring): the WHOLE interval sits
        # above alpha on `_one_sided_low_permutation_p_value`'s own rejection
        # count — measured, not the high-side direction originally assumed.
        assert tr_lower > CALIBRATION_FAST.alpha
