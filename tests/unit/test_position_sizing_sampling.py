"""Unit tests for P6 (position sizing sampling and estimators, registry item 4a/4b/4c).

DG12: Layer 5's drawdown/ruin simulation must sample trade sequences WITH
replacement (Vince eq. 5.04/5.05), not permute a fixed multiset. RS3/RS4:
Vince HPRs are declared PER_TRADE on the result object, never ALL_BARS.
"""

import numpy as np
import pytest
from scipy.stats import norm

from src.core.position_sizing import quantile_order_statistic_ci, vince_drawdown_risk
from src.core.result_types.position_sizing_results import VinceDrawdownRiskResult
from src.core.return_series import ReturnSeriesKind

# Analytical two-trade fixture: one +50% winner, one -50% loser (log space).
# WITHOUT replacement there are only 2! = 2 orderings of this fixed multiset —
# [up, down] and [down, up] — and because log returns are additive, summing a
# fixed multiset in any order gives the SAME terminal equity (0.75 * C) and,
# as shown below, the SAME per-path max drawdown (0.5) on both orderings. So
# under permutation-without-replacement, path_max_dds is degenerate: every
# path is exactly 0.5, and the ceiling can never exceed 0.5.
#
#   [up, down]: equity [C, 1.5C, 0.75C] -> running max [C, 1.5C, 1.5C]
#               dd = [0, 0, 0.5]                 -> path max dd = 0.5
#   [down, up]: equity [C, 0.5C, 0.75C] -> running max [C, C, C]
#               dd = [0, 0.5, 0.25]              -> path max dd = 0.5
#
# WITH replacement, the [down, down] sequence becomes reachable (the same
# losing trade is drawn twice) and produces a strictly larger drawdown that
# no permutation of this multiset can ever produce:
#
#   [down, down]: equity [C, 0.5C, 0.25C] -> running max [C, C, C]
#                 dd = [0, 0.5, 0.75]             -> path max dd = 0.75
_UP = np.log(1.5)
_DOWN = np.log(0.5)
_TWO_TRADE_FIXTURE = np.array([_UP, _DOWN])


class TestWithReplacementSampling:
    """6.1 RED: repeated losses are reachable, terminal equity varies across paths."""

    def test_repeated_losing_outcome_is_reachable(self):
        """path_max_dds_distribution must contain a value only [down, down]
        (a repeated draw) can produce — impossible under permutation of a
        fixed 2-element multiset, whose ceiling is 0.5 (see module docstring).
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.01, random_state=42)[0]

        assert result.path_max_dds_distribution is not None
        observed_max = float(np.max(result.path_max_dds_distribution))
        assert observed_max > 0.6, (
            f"observed max per-path drawdown {observed_max:.4f} never exceeded the "
            "0.5 ceiling that permutation-without-replacement imposes on this fixture — "
            "sequences are not being sampled with replacement"
        )

    def test_terminal_equity_varies_across_paths(self):
        """Because log returns are additive, EVERY without-replacement permutation
        of a fixed multiset sums to the identical terminal equity — so the
        per-path max-drawdown distribution collapsing to a single repeated value
        (std == 0) is the signature of the old permutation-only sampler. With
        replacement, distinct multisets ([up,up], [up,down]/[down,up], [down,down])
        are reachable and their sums differ, so the distribution has real spread.
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.01, random_state=7)[0]

        assert result.path_max_dds_distribution is not None
        spread = float(np.std(result.path_max_dds_distribution))
        assert spread > 0.05, (
            f"per-path max-drawdown distribution has std={spread:.6f} — a fixed multiset "
            "summed in every order produces identical terminal equity, so near-zero spread "
            "means paths are still permutations of one multiset, not independent "
            "with-replacement draws"
        )


class TestP99QuantileMaxDrawdown:
    """6.5: max_dd reports the p99 quantile of the per-path distribution, not max(paths)."""

    def test_max_dd_matches_declared_quantile_level(self):
        np.random.seed(0)
        trades = np.random.normal(-0.001, 0.02, 60)

        result = vince_drawdown_risk([trades], confidence=0.95, error=0.02, random_state=11)[0]

        assert result.path_max_dds_distribution is not None
        assert result.max_dd_quantile_level == pytest.approx(0.99)
        expected = float(np.quantile(result.path_max_dds_distribution, result.max_dd_quantile_level))
        assert result.max_dd == pytest.approx(expected, rel=1e-9)


class TestNSimsPerTargetEstimator:
    """6.6: n_sims is sized per target estimator and the choice is recorded."""

    def test_target_n_sims_fields_are_populated_and_positive(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.02, random_state=1)[0]

        assert result.n_sims_target_ruin_risk is not None
        assert result.n_sims_target_car is not None
        assert result.n_sims_target_ruin_risk > 0
        assert result.n_sims_target_car > 0
        assert result.n_sims_rationale

    def test_ruin_risk_uses_worst_case_p_half_car_uses_target_quantile(self):
        """Ruin risk's proportion formula (p=0.5) is variance-maximizing over
        [0,1], so for any confidence != 0.5 it must require AT LEAST as many
        simulations as CAR's quantile-precision formula (p=confidence), since
        p(1-p) is maximized at p=0.5.
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.02, random_state=1)[0]

        assert result.n_sims_target_ruin_risk >= result.n_sims_target_car


class TestPerTradeSeriesDeclaration:
    """6.3 RED: Layer 5 (Vince HPRs) declares PER_TRADE, never ALL_BARS. RS3/RS4."""

    def test_vince_result_declares_per_trade(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, random_state=42)[0]

        assert isinstance(result, VinceDrawdownRiskResult)
        assert result.series_kind is ReturnSeriesKind.PER_TRADE
        assert result.series_kind is not ReturnSeriesKind.ALL_BARS
        assert result.series_kind is not ReturnSeriesKind.IN_MARKET_BARS


class TestRankPrecisionContract:
    """6.6-F7: the binomial sizing controls RANK precision, and an inadmissible
    rank error must raise instead of silently sizing (weak-spots verdict A).
    """

    def test_inadmissible_rank_error_raises(self):
        """The guard is derivation-consistent: the rank band is [p-err, p+err],
        so it reaches the top of the probability scale exactly when
        ``err >= 1 - p``. At quantile_level=0.99 the limit is 0.01, so err=0.01
        is inadmissible (the T3 study's `confidence=0.99 -> n_car=656` case,
        whose band [0.98, 1.00] is pinned to the sample maximum).
        """
        with pytest.raises(ValueError) as excinfo:
            vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.99, ci_level=0.95, error=0.01, random_state=1)

        message = str(excinfo.value)
        assert "0.01" in message, f"error message must name the rejected error, got: {message}"
        assert "0.99" in message, f"error message must name the quantile level, got: {message}"
        assert "1.0 (the sample maximum)" in message, (
            f"error message must state the TRUE consequence -- the band reaching 1.0 -- got: {message}"
        )

    def test_admissible_rank_error_below_the_limit_still_sizes(self):
        """Triangulation: the same quantile_level with err strictly under
        1 - p = 0.01 is admissible and produces a positive simulation count.
        """
        result = vince_drawdown_risk(
            [_TWO_TRADE_FIXTURE], quantile_level=0.99, ci_level=0.95, error=0.004, random_state=1
        )[0]

        assert result.n_simulations > 0
        assert result.quantile_level == pytest.approx(0.99)

    def test_rank_band_reaching_the_bottom_of_the_scale_is_also_rejected(self):
        """The band is two-sided, so the guard must be too. ``quantile_level=0.02``
        with ``error=0.02`` gives the band [0.00, 0.04]: its LOWER edge is pinned
        to the sample minimum, an order statistic no simulation count can buy
        precision for — exactly the mirror image of the p+error >= 1.0 case.
        """
        with pytest.raises(ValueError) as excinfo:
            vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.02, ci_level=0.95, error=0.02, random_state=1)

        message = str(excinfo.value)
        assert "0.0 (the sample minimum)" in message, (
            f"error message must state the TRUE consequence -- the band reaching 0.0 -- got: {message}"
        )

    def test_rank_error_between_the_old_and_new_limits_is_admissible(self):
        """The previous guard used (1-p)/2, which rejected bands that the sample
        can resolve perfectly well. At p=0.95 the band for err=0.03 is
        [0.92, 0.98] -- nowhere near 1.0 -- so it must be ACCEPTED.
        """
        result = vince_drawdown_risk(
            [_TWO_TRADE_FIXTURE], quantile_level=0.95, ci_level=0.95, error=0.03, random_state=1
        )[0]

        assert result.rank_error == pytest.approx(0.03)
        assert result.n_simulations > 0


class TestAdaptiveDefaultRankError:
    """6.6-F7 fix round 1: omitting ``error`` resolves it from quantile_level.

    A fixed 0.01 default is inadmissible for any p above 0.99 and sits at the
    boundary for p=0.99 itself, so an omitted error resolves to
    ``min(0.01, (1 - quantile_level)/2)`` -- always strictly inside the guard.
    """

    def test_p95_default_is_unchanged(self):
        """Regression pin: the historical p=0.95 sizing must not move."""
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.95, ci_level=0.95, random_state=1)[0]

        assert result.rank_error == pytest.approx(0.01)
        assert result.n_sims_target_ruin_risk == 9603
        assert result.n_sims_target_car == 1824
        assert result.n_simulations == 9603

    def test_p99_default_resolves_instead_of_raising(self):
        """With a fixed 0.01 default, quantile_level=0.99 could not be requested
        at all: the guard rejected its own default. The adaptive default
        resolves error=0.005 and sizes normally.
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.99, ci_level=0.95, random_state=1)[0]

        assert result.rank_error == pytest.approx(0.005)
        assert result.n_sims_target_ruin_risk == 38414
        assert result.n_simulations == 38414

    def test_resolved_error_is_recorded_on_the_result(self):
        """Explicitly passed errors are reported verbatim, so a reader can always
        tell which rank band the count was sized for.
        """
        result = vince_drawdown_risk(
            [_TWO_TRADE_FIXTURE], quantile_level=0.95, ci_level=0.95, error=0.02, random_state=1
        )[0]

        assert result.rank_error == pytest.approx(0.02)


class TestNSimsRationaleScope:
    """6.6-F7: two scope guards on the typed rationale, and only two.

    Prose is not behaviour, so this pins exactly the two claims a reader could
    act on wrongly if they went missing: WHAT the sizing formula controls (rank,
    not value precision) and WHAT the reported intervals cover (the resampling
    distribution, not the finite trade sample). Every other substring assertion
    on this string was churn — it broke on wording, never on a defect.
    """

    def test_rationale_scopes_the_sizing_to_rank_precision_and_the_ci_to_resampling(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.95, ci_level=0.95, random_state=1)[0]

        rationale = result.n_sims_rationale.lower()
        assert "rank" in rationale, f"rationale must state RANK (not value) precision, got: {rationale}"
        assert "resampling distribution" in rationale, f"rationale must scope the CI, got: {rationale}"


class TestQuantileOrderStatisticCI:
    """6.6a: the exact distribution-free order-statistic CI primitive."""

    def test_matches_the_textbook_median_interval_for_n20(self):
        """Closed-form check. For n=20, p=0.5, ci_level=0.95 the classical
        distribution-free median interval is [X_(6), X_(15)]: with B~Bin(20,0.5),
        F(5)=0.0207 < 0.025 <= F(6) and F(13)=0.9423 < 0.975 <= F(14), so the
        realized coverage is F(14)-F(5) = 0.9586 >= 0.95.
        """
        values = np.arange(1.0, 21.0)

        lower, upper = quantile_order_statistic_ci(values, quantile_level=0.5, ci_level=0.95)

        assert lower == pytest.approx(6.0)
        assert upper == pytest.approx(15.0)

    def test_bounds_are_sample_order_statistics_bracketing_the_quantile(self):
        """Triangulation with a different quantile: the bounds must be actual
        observed values (never interpolated) and must bracket the sample quantile.
        """
        values = np.asarray(sorted(np.random.default_rng(4).standard_normal(2000)))

        lower, upper = quantile_order_statistic_ci(values, quantile_level=0.95, ci_level=0.95)

        assert lower in values
        assert upper in values
        assert lower < float(np.quantile(values, 0.95)) < upper

    def test_is_exported_from_the_core_package(self):
        """The primitive is part of the public statistical surface, so it must be
        reachable the same way ``vince_drawdown_risk`` is.
        """
        from src.core import quantile_order_statistic_ci as exported

        assert exported is quantile_order_statistic_ci

    def test_raises_when_the_binomial_rank_runs_off_the_sample(self):
        """n=50 at p=0.99, ci=0.95 needs upper rank 51 -- one past the sample.
        Clamping it back to n silently returns a one-sided interval whose real
        coverage is below nominal, so it must raise and say what n would resolve.
        """
        values = np.linspace(0.0, 1.0, 50)

        with pytest.raises(ValueError) as excinfo:
            quantile_order_statistic_ci(values, quantile_level=0.99, ci_level=0.95)

        message = str(excinfo.value)
        assert "50" in message, f"message must name the sample size, got: {message}"
        assert "0.99" in message, f"message must name the quantile level, got: {message}"
        assert "0.95" in message, f"message must name the ci level, got: {message}"
        assert "368" in message, f"message must name the minimum resolving n, got: {message}"

    def test_the_reported_minimum_n_actually_resolves(self):
        """Triangulation: the n named in the error message must itself succeed."""
        values = np.linspace(0.0, 1.0, 368)

        lower, upper = quantile_order_statistic_ci(values, quantile_level=0.99, ci_level=0.95)

        assert lower < upper

    def test_interval_widens_with_the_ci_level(self):
        """Same sample, same quantile: a 0.99 interval must contain the 0.80 one."""
        values = np.random.default_rng(9).standard_normal(2000)

        lo80, hi80 = quantile_order_statistic_ci(values, quantile_level=0.95, ci_level=0.80)
        lo99, hi99 = quantile_order_statistic_ci(values, quantile_level=0.95, ci_level=0.99)

        assert lo99 <= lo80
        assert hi99 >= hi80
        assert (hi99 - lo99) > (hi80 - lo80)


class TestReportedQuantileConfidenceIntervals:
    """6.6a/6.6b: CAR p95 and max_dd p99 each carry exact order-statistic bounds."""

    def test_car_and_max_dd_carry_ci_bounds_around_their_point_estimates(self):
        np.random.seed(0)
        trades = np.random.normal(-0.001, 0.02, 40)

        result = vince_drawdown_risk([trades], quantile_level=0.95, ci_level=0.95, error=0.02, random_state=13)[0]

        assert result.ci_level == pytest.approx(0.95)
        assert result.car_ci_lower <= result.car <= result.car_ci_upper
        assert result.max_dd_ci_lower <= result.max_dd <= result.max_dd_ci_upper
        assert result.car_ci_lower < result.car_ci_upper
        assert result.max_dd_ci_lower < result.max_dd_ci_upper

    def test_ci_bounds_are_order_statistics_of_the_simulated_paths(self):
        """The bounds must be values actually drawn in the simulation — that is
        what makes the interval distribution-free rather than a normal approximation.
        """
        np.random.seed(0)
        trades = np.random.normal(-0.001, 0.02, 40)

        result = vince_drawdown_risk([trades], quantile_level=0.95, ci_level=0.95, error=0.02, random_state=13)[0]

        paths = result.path_max_dds_distribution
        expected_car_ci = quantile_order_statistic_ci(paths, quantile_level=0.95, ci_level=0.95)
        expected_max_dd_ci = quantile_order_statistic_ci(
            paths, quantile_level=result.max_dd_quantile_level, ci_level=0.95
        )

        assert (result.car_ci_lower, result.car_ci_upper) == pytest.approx(expected_car_ci)
        assert (result.max_dd_ci_lower, result.max_dd_ci_upper) == pytest.approx(expected_max_dd_ci)


class TestQuantileLevelCiLevelSplit:
    """6.6b: `confidence` conflated the reported quantile with the CI/sizing level."""

    def test_quantile_level_selects_the_reported_car_quantile(self):
        np.random.seed(0)
        trades = np.random.normal(-0.001, 0.02, 40)

        result = vince_drawdown_risk([trades], quantile_level=0.90, ci_level=0.99, error=0.02, random_state=3)[0]

        assert result.quantile_level == pytest.approx(0.90)
        assert result.ci_level == pytest.approx(0.99)
        expected_car = float(np.quantile(result.path_max_dds_distribution, 0.90))
        assert result.car == pytest.approx(expected_car, rel=1e-9)

    def test_ci_level_alone_drives_the_z_used_for_sizing(self):
        """quantile_level fixed, ci_level raised: the ruin-risk target count must
        grow by exactly the ratio of squared z-scores, proving ci_level (not the
        reported quantile) is what the sizing formula consumes.
        """
        result_95 = vince_drawdown_risk(
            [_TWO_TRADE_FIXTURE], quantile_level=0.90, ci_level=0.95, error=0.02, random_state=3
        )[0]
        result_99 = vince_drawdown_risk(
            [_TWO_TRADE_FIXTURE], quantile_level=0.90, ci_level=0.99, error=0.02, random_state=3
        )[0]

        z95 = norm.ppf(1 - (1 - 0.95) / 2)
        z99 = norm.ppf(1 - (1 - 0.99) / 2)
        expected_ratio = (z99 / z95) ** 2
        observed_ratio = result_99.n_sims_target_ruin_risk / result_95.n_sims_target_ruin_risk

        assert observed_ratio == pytest.approx(expected_ratio, rel=1e-3)

    def test_legacy_confidence_keyword_seeds_both_levels(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.90, error=0.02, random_state=3)[0]

        assert result.quantile_level == pytest.approx(0.90)
        assert result.ci_level == pytest.approx(0.90)


class TestPerArrayFailuresPropagate:
    """Round 2, finding 1: per-array exceptions must NOT be swallowed into zeros.

    ``_cpu_sequential_processing``/``_cpu_batch_processing`` used to wrap every
    per-array call in ``except Exception`` and substitute an all-zero result.
    A zeroed ``VinceDrawdownRiskResult`` is not "no answer": it reads as
    max_dd=0, car=0, ruin_risk=0 — a perfectly safe strategy — and Layer 5,
    ``metrics.py`` and the optimizer all consume it as if it were measured.
    CLAUDE.md: no swallowing errors without throwing.
    """

    def test_insufficient_sizing_raises_instead_of_returning_a_zeroed_result(self):
        """quantile_level=0.90, ci_level=0.95, error=0.06 sizes n_sims=266, which
        cannot support the two-sided order-statistic interval for the reported
        max_dd p99 (that needs n>=368). The interval primitive raises; before this
        fix the raise was caught per array and reported as zeros.
        """
        with pytest.raises(ValueError):
            vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.90, ci_level=0.95, error=0.06, random_state=1)

    def test_empty_trade_array_raises_instead_of_returning_a_zeroed_result(self):
        """Zero trades cannot produce a drawdown distribution. Reporting
        max_dd=0/ruin_risk=0 for an empty input is a fabricated measurement, so
        the empty case is rejected explicitly rather than routed to an empty result.
        """
        with pytest.raises(ValueError) as excinfo:
            vince_drawdown_risk([np.array([])], quantile_level=0.95, ci_level=0.95, random_state=1)

        assert "empty" in str(excinfo.value).lower()


class TestNSimsSufficiencyAndCeiling:
    """Round 2, finding 2: the simulation count is validated at the entry point.

    Both bounds are pure functions of (quantile_level, error, ci_level), so both
    are resolved next to ``_resolve_rank_error`` — before any array is touched
    and before any memory is allocated — instead of surfacing from deep inside a
    per-array call where the failure used to be swallowed.
    """

    def test_n_sims_below_the_order_statistic_minimum_raises_naming_both_counts(self):
        with pytest.raises(ValueError) as excinfo:
            vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.90, ci_level=0.95, error=0.06, random_state=1)

        message = str(excinfo.value)
        assert "266" in message, f"message must name the resolved n_sims, got: {message}"
        assert "368" in message, f"message must name the minimum resolving n, got: {message}"
        assert "0.06" in message, f"message must name the error that produced it, got: {message}"
        assert "0.99" in message, f"message must name the quantile that needs the minimum, got: {message}"

    def test_the_reported_resolving_error_actually_resolves(self):
        """Triangulation: the message points at a smaller ``error``; halving it
        quadruples n_sims past the minimum and the same call then succeeds.
        """
        result = vince_drawdown_risk(
            [_TWO_TRADE_FIXTURE], quantile_level=0.90, ci_level=0.95, error=0.03, random_state=1
        )[0]

        assert result.n_simulations >= 368

    def test_ceiling_rejects_a_configuration_that_would_allocate_unbounded_memory(self):
        """quantile_level=0.999 resolves error=0.0005 and asks for 3,841,458 paths.
        At 50 trades that is ~2 GB of int64 index + float64 equity/running-max/
        drawdown matrices, so it must be refused with the numbers named rather
        than attempted.
        """
        with pytest.raises(ValueError) as excinfo:
            vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.999, ci_level=0.95, random_state=1)

        message = str(excinfo.value)
        assert "3841458" in message, f"message must name the requested n_sims, got: {message}"
        assert "1000000" in message, f"message must name the ceiling, got: {message}"
        assert "0.0005" in message, f"message must name the resolved error, got: {message}"
        assert "0.999" in message, f"message must name the quantile level, got: {message}"


# Low-volatility fixture for the CAGR-horizon study: 50 trades keeps the horizon
# meaningful, and the small sigma keeps the Monte Carlo noise on the mean final
# equity well under the tolerances below (see each test's derivation).
_HORIZON_TRADES = np.random.default_rng(20260822).normal(0.001, 0.005, 50)
_FLAT_UP_TRADES = np.full(20, np.log(1.01))


class TestCagrHorizon:
    """F7-c: the CAGR horizon is the caller-supplied WINDOW (bars/years), never
    inferred from n_trades or n_sims.

    Round 2 (P6-F7) replaced ``num_periods = n_sims`` with ``num_periods =
    n_trades`` — an improvement, but still not a clock: a resampled path replays
    every trade in the array, but those trades were placed somewhere across the
    calibration window, and the window's bar span is what elapsed, regardless of
    how many trades the strategy placed in it. This is the F7-c follow-up fix.
    """

    def test_cagr_annualizes_over_the_window_horizon(self):
        """Zero-noise closed form. 20 identical +1% trades make every path
        identical, so mean final equity is exactly ``C * 1.01**20``. The window is
        252 bars at 252 bars/year (one year), decoupled from the 20-trade count.
        """
        result = vince_drawdown_risk(
            [_FLAT_UP_TRADES],
            quantile_level=0.95,
            ci_level=0.95,
            horizon_bars=252,
            periods_per_year=252,
            random_state=5,
        )[0]

        assert result.cagr_horizon_bars == 252
        assert result.cagr_horizon_years == pytest.approx(1.0)
        assert result.cagr == pytest.approx(1.01**20 - 1, rel=1e-9)

    def test_cagr_horizon_trades_attribute_is_gone(self):
        """`cagr_horizon_trades` is replaced, not aliased (no back-compat shim)."""
        result = vince_drawdown_risk(
            [_FLAT_UP_TRADES], quantile_level=0.95, ci_level=0.95, horizon_bars=252, periods_per_year=252
        )[0]

        with pytest.raises(AttributeError):
            result.cagr_horizon_trades

    def test_doubling_the_window_halves_the_cagr_exponent(self):
        """Same terminal equity multiple (20 identical +1% trades), the window
        doubled from 1 year to 2: ``cagr_2y = E**(1/2) - 1`` vs
        ``cagr_1y = E**(1/1) - 1``, i.e. ``(1+cagr_2y) == (1+cagr_1y)**(1/2)``.
        """
        one_year = vince_drawdown_risk(
            [_FLAT_UP_TRADES],
            quantile_level=0.95,
            ci_level=0.95,
            horizon_bars=252,
            periods_per_year=252,
            random_state=5,
        )[0]
        two_years = vince_drawdown_risk(
            [_FLAT_UP_TRADES],
            quantile_level=0.95,
            ci_level=0.95,
            horizon_bars=504,
            periods_per_year=252,
            random_state=5,
        )[0]

        terminal_multiple = 1.01**20
        assert one_year.cagr == pytest.approx(terminal_multiple ** (1 / 1.0) - 1, rel=1e-9)
        assert two_years.cagr == pytest.approx(terminal_multiple ** (1 / 2.0) - 1, rel=1e-9)
        assert (1 + two_years.cagr) == pytest.approx((1 + one_year.cagr) ** (1 / 2.0), rel=1e-9)

    def test_cagr_and_rrr_are_invariant_to_n_trades_for_a_fixed_window(self):
        """Same terminal equity multiple, same window, different trade counts:
        one array holds it as a single trade, the other spreads it across 20
        identical trades. With n_trades=1 the with-replacement sampler is
        degenerate (every path is that one trade repeated once), so both are
        zero-Monte-Carlo-noise and must match exactly.
        """
        single_trade = np.array([np.log(1.01) * 20])  # same total log return as 20x +1%

        many_trades = vince_drawdown_risk(
            [_FLAT_UP_TRADES], quantile_level=0.95, ci_level=0.95, horizon_bars=252, periods_per_year=252
        )[0]
        one_trade = vince_drawdown_risk(
            [single_trade], quantile_level=0.95, ci_level=0.95, horizon_bars=252, periods_per_year=252
        )[0]

        assert one_trade.cagr == pytest.approx(many_trades.cagr, rel=1e-9)
        # Both fixtures never draw down (strictly positive returns), so car=0 and
        # rrr is NaN by construction (rrr = cagr/car, undefined at car=0) on BOTH
        # sides -- nan_ok=True asserts that shared undefinedness rather than a value.
        assert one_trade.rrr == pytest.approx(many_trades.rrr, rel=1e-9, nan_ok=True)

    def test_cagr_and_rrr_are_invariant_to_n_sims(self):
        """error 0.02 -> 0.01 quadruples n_sims (2401 -> 9603). The reported CAGR
        is an estimate of the same population quantity at both budgets, so it may
        only move by Monte Carlo error (~1.5% here), never by the 4x factor the
        n_sims horizon used to impose.
        """
        coarse = vince_drawdown_risk(
            [_HORIZON_TRADES],
            quantile_level=0.95,
            ci_level=0.95,
            error=0.02,
            horizon_bars=50,
            periods_per_year=50,
            random_state=7,
        )[0]
        fine = vince_drawdown_risk(
            [_HORIZON_TRADES],
            quantile_level=0.95,
            ci_level=0.95,
            error=0.01,
            horizon_bars=50,
            periods_per_year=50,
            random_state=7,
        )[0]

        assert fine.n_simulations > 3.9 * coarse.n_simulations
        assert fine.cagr == pytest.approx(coarse.cagr, rel=0.05)
        assert fine.rrr == pytest.approx(coarse.rrr, rel=0.10)

    def test_cagr_and_rrr_are_invariant_to_ci_level(self):
        """ci_level buys interval coverage, not a different reporting horizon.
        Raising it 0.95 -> 0.99 raises n_sims by (z99/z95)^2 ~ 1.73x, which under
        the old horizon moved the reported CAGR by the same factor.
        """
        at_95 = vince_drawdown_risk(
            [_HORIZON_TRADES],
            quantile_level=0.95,
            ci_level=0.95,
            error=0.01,
            horizon_bars=50,
            periods_per_year=50,
            random_state=7,
        )[0]
        at_99 = vince_drawdown_risk(
            [_HORIZON_TRADES],
            quantile_level=0.95,
            ci_level=0.99,
            error=0.01,
            horizon_bars=50,
            periods_per_year=50,
            random_state=7,
        )[0]

        assert at_99.n_simulations > at_95.n_simulations
        assert at_99.cagr == pytest.approx(at_95.cagr, rel=0.05)
        assert at_99.rrr == pytest.approx(at_95.rrr, rel=0.10)


class TestCagrHorizonResolution:
    """F7-c: the horizon spec itself -- both ways to give it, and the two error
    shapes (partial spec, ambiguous spec)."""

    def test_no_horizon_at_all_leaves_cagr_and_rrr_nan_without_raising(self):
        """A caller that only wants car/max_dd/ruin_risk (e.g. find_optimal_f)
        must not be forced to invent a horizon."""
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.95, ci_level=0.95, random_state=1)[0]

        assert np.isnan(result.cagr)
        assert np.isnan(result.rrr)
        assert result.cagr_horizon_bars is None
        assert result.cagr_horizon_years is None

    def test_horizon_bars_without_periods_per_year_raises(self):
        with pytest.raises(ValueError, match="both are required"):
            vince_drawdown_risk(
                [_TWO_TRADE_FIXTURE], quantile_level=0.95, ci_level=0.95, horizon_bars=252, random_state=1
            )

    def test_periods_per_year_without_horizon_bars_raises(self):
        with pytest.raises(ValueError, match="both are required"):
            vince_drawdown_risk(
                [_TWO_TRADE_FIXTURE], quantile_level=0.95, ci_level=0.95, periods_per_year=252, random_state=1
            )

    def test_horizon_years_directly_is_accepted(self):
        result = vince_drawdown_risk(
            [_FLAT_UP_TRADES], quantile_level=0.95, ci_level=0.95, horizon_years=1.0, random_state=5
        )[0]

        assert result.cagr_horizon_bars is None
        assert result.cagr_horizon_years == pytest.approx(1.0)
        assert result.cagr == pytest.approx(1.01**20 - 1, rel=1e-9)

    def test_horizon_years_together_with_horizon_bars_is_ambiguous_and_raises(self):
        with pytest.raises(ValueError, match="pass either"):
            vince_drawdown_risk(
                [_TWO_TRADE_FIXTURE],
                quantile_level=0.95,
                ci_level=0.95,
                horizon_bars=252,
                periods_per_year=252,
                horizon_years=1.0,
                random_state=1,
            )


class TestCellBound:
    """F7-c batch item b: MAX_N_SIMULATIONS caps PATHS only; a large n_trades at a
    path count under that ceiling must still be refused on n_sims x n_trades cells.
    """

    def test_a_large_n_trades_at_an_admissible_n_sims_still_raises(self):
        """quantile_level=0.95 with the default adaptive error resolves
        n_sims=9603 (well under MAX_N_SIMULATIONS=1_000_000), but 9603 * 6000 =
        57,618,000 cells exceeds MAX_N_CELLS = 1_000_000 * 50 = 50,000,000.
        """
        large_trades = np.random.default_rng(2026).normal(0.0, 0.01, 6000)

        with pytest.raises(ValueError) as excinfo:
            vince_drawdown_risk([large_trades], quantile_level=0.95, ci_level=0.95, random_state=1)

        message = str(excinfo.value)
        assert "9603" in message, f"message must name the resolved n_sims, got: {message}"
        assert "6000" in message, f"message must name n_trades, got: {message}"
        assert "50000000" in message, f"message must name MAX_N_CELLS, got: {message}"
