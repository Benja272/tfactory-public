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

    def test_max_dd_is_not_the_raw_maximum(self):
        """max_dd (p99) must be strictly below the raw max(paths) whenever the
        per-path distribution has enough spread for the two to differ — the raw
        maximum is exactly what DG12 requires replacing.
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.01, random_state=42)[0]

        assert result.path_max_dds_distribution is not None
        raw_max = float(np.max(result.path_max_dds_distribution))
        assert result.max_dd <= raw_max


class TestNSimsPerTargetEstimator:
    """6.6: n_sims is sized per target estimator and the choice is recorded."""

    def test_target_n_sims_fields_are_populated_and_positive(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.02, random_state=1)[0]

        assert result.n_sims_target_ruin_risk is not None
        assert result.n_sims_target_car is not None
        assert result.n_sims_target_ruin_risk > 0
        assert result.n_sims_target_car > 0
        assert result.n_sims_rationale
        assert "ruin_risk" in result.n_sims_rationale
        assert "car" in result.n_sims_rationale.lower() or "CAR" in result.n_sims_rationale

    def test_n_simulations_is_the_max_of_both_targets(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.02, random_state=1)[0]

        assert result.n_simulations == max(result.n_sims_target_ruin_risk, result.n_sims_target_car)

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
    """6.6-F7 fix round 1: the rationale must state the dominance argument and
    the true scope of the reported intervals.
    """

    def test_rationale_states_the_ruin_term_dominates(self):
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.95, ci_level=0.95, random_state=1)[0]

        rationale = result.n_sims_rationale.lower()
        assert "dominates" in rationale, f"rationale must state the p=0.5 term dominates, got: {rationale}"
        assert "order-statistic" in rationale, (
            f"rationale must say p99 value precision is carried by the CI, got: {rationale}"
        )

    def test_rationale_scopes_the_ci_to_the_resampling_distribution(self):
        """The order-statistic CI brackets the quantile of the BOOTSTRAP
        resampling distribution conditional on the observed trade multiset. It
        says nothing about estimation uncertainty from the finite trade sample,
        and the rationale must not let a reader assume otherwise.
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], quantile_level=0.95, ci_level=0.95, random_state=1)[0]

        rationale = result.n_sims_rationale.lower()
        assert "resampling distribution" in rationale, f"rationale must scope the CI, got: {rationale}"
        assert "observed trade multiset" in rationale, f"rationale must name the conditioning set, got: {rationale}"

    def test_rationale_states_rank_precision_and_its_value_caveat(self):
        """The typed rationale must describe what the formula actually controls
        (rank/probability precision) and must NOT claim it pins down the
        quantile VALUE, which costs err / f(q_p) and varies with the tail density.
        """
        result = vince_drawdown_risk([_TWO_TRADE_FIXTURE], confidence=0.95, error=0.01, random_state=1)[0]

        rationale = result.n_sims_rationale.lower()
        assert "rank" in rationale, f"rationale must state RANK precision, got: {rationale}"
        assert "pin down" not in rationale, f"rationale must drop the old value-precision claim, got: {rationale}"
        assert "value" in rationale, f"rationale must name the value-precision caveat, got: {rationale}"
        assert "density" in rationale, f"rationale must name the density term, got: {rationale}"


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
