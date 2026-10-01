"""RED/GREEN tests for the resampling p-value primitive (DG1, DG2, registry items 1/16).

See ``openspec/changes/statistical-calibration-audit/tasks.md`` 2.1-2.2.
"""

import numpy as np
import pytest

from src.simulation.resampling import (
    Alternative,
    ResamplingPValue,
    SequentialResamplingPValue,
    besag_clifford_p_value,
    besag_clifford_stop_point,
    resampling_p_value,
)


class TestFloorIsRespected:
    """DG1 scenario: with m valid resamples and none more extreme, p == 1/(m+1), never 0.0."""

    def test_p_value_never_zero_when_none_more_extreme(self):
        null_stats = np.full(30, -1.0)  # 30 valid replicates, all strictly below observed
        observed = 100.0

        result = resampling_p_value(observed, null_stats, Alternative.GREATER)

        assert isinstance(result, ResamplingPValue)
        assert result.n_valid == 30
        assert result.n_better == 0
        assert result.p_value == pytest.approx(1 / 31)
        assert result.p_value != 0.0
        assert result.p_min == pytest.approx(1 / 31)
        assert result.alternative is Alternative.GREATER

    def test_reintroducing_b_over_m_would_reach_zero(self):
        """The naive b/m formula reaches exactly 0.0 here; the primitive must not."""
        null_stats = np.full(9, -1.0)
        observed = 100.0

        naive_b_over_m = np.sum(null_stats >= observed) / len(null_stats)
        result = resampling_p_value(observed, null_stats, Alternative.GREATER)

        assert naive_b_over_m == 0.0
        assert result.p_value == pytest.approx(0.1)
        assert result.p_value > 0.0


class TestFailedReplicatesExcludedNeverFilled:
    """DG2 scenarios: failed replicates reduce the denominator, never insert 0.0."""

    def test_sparse_evidence_cannot_claim_significance(self):
        # 15 valid replicates (none extreme), 15 failed (non-finite) of 30 attempted.
        valid = np.full(15, -1.0)
        failed = np.full(15, np.nan)
        null_stats = np.concatenate([valid, failed])
        observed = 0.0

        result = resampling_p_value(observed, null_stats, Alternative.GREATER, n_attempted=30)

        assert result.n_valid == 15
        assert result.n_attempted == 30
        assert result.p_min == pytest.approx(0.0625)
        assert result.p_min > 0.05  # smallest attainable p cannot clear alpha=0.05
        assert result.p_value >= result.p_min

    def test_majority_attempted_failure_reports_attempted_and_valid_counts(self):
        # 14 valid of 30 attempted (16 failed = 53.3% > 50%): NOT_VALIDATABLE guard territory.
        valid = np.full(14, -1.0)
        failed = np.full(16, np.inf * -1)  # non-finite: -inf is also excluded, not just nan
        null_stats = np.concatenate([valid, failed])
        observed = 0.0

        result = resampling_p_value(observed, null_stats, Alternative.GREATER, n_attempted=30)

        assert result.n_valid == 14
        assert result.n_attempted == 30
        failure_fraction = (result.n_attempted - result.n_valid) / result.n_attempted
        assert failure_fraction > 0.5
        # A failed replicate is never counted as "better" by insertion of a fabricated 0.0.
        assert result.n_better <= result.n_valid

    def test_failed_replicates_never_filled_with_zero(self):
        # If failures were filled with 0.0 instead of excluded, a negative observed
        # statistic would count every failure as "better", inflating n_better/n_valid.
        valid = np.array([-5.0])
        failed = np.full(9, np.nan)
        null_stats = np.concatenate([valid, failed])
        observed = -1.0

        result = resampling_p_value(observed, null_stats, Alternative.GREATER, n_attempted=10)

        assert result.n_valid == 1  # only the one real draw counts
        assert result.n_better == 0  # -5.0 < -1.0, not "better" under GREATER
        assert result.p_value == pytest.approx(0.5)  # (0+1)/(1+1), not deflated by fake zeros


class TestAlternatives:
    def test_less_alternative(self):
        null_stats = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = resampling_p_value(0.5, null_stats, Alternative.LESS)
        assert result.n_better == 0
        assert result.p_value == pytest.approx(1 / 6)

    def test_two_sided_alternative(self):
        null_stats = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        result = resampling_p_value(2.0, null_stats, Alternative.TWO_SIDED)
        assert result.n_better == 2  # |-3|=3 and |3|=3 both >= |2.0|
        assert result.p_value == pytest.approx(3 / 6)


class TestBesagCliffordStopPoint:
    """E.14 (GP4): replicates are read in seed order; the stop point is the
    attempted count L at which the h-th VALID exceedance occurs."""

    def test_stops_at_the_h_th_exceedance(self):
        null_stats = np.array([0.1, 2.0, 0.3, 5.0, 0.2, 3.0, 4.0])
        assert besag_clifford_stop_point(1.0, null_stats, Alternative.GREATER, stop_h=1) == 2
        assert besag_clifford_stop_point(1.0, null_stats, Alternative.GREATER, stop_h=3) == 6

    def test_invalid_replicates_are_attempted_but_never_exceed(self):
        null_stats = np.array([np.nan, 2.0, np.inf, np.nan, 3.0])
        assert besag_clifford_stop_point(1.0, null_stats, Alternative.GREATER, stop_h=2) == 5

    def test_too_few_exceedances_never_stop(self):
        null_stats = np.array([0.1, 2.0, 0.3])
        assert besag_clifford_stop_point(1.0, null_stats, Alternative.GREATER, stop_h=2) is None

    def test_exceedance_follows_the_alternative(self):
        null_stats = np.array([0.5, 2.0, -3.0, 0.1])
        assert besag_clifford_stop_point(1.0, null_stats, Alternative.LESS, stop_h=2) == 3
        assert besag_clifford_stop_point(1.0, null_stats, Alternative.TWO_SIDED, stop_h=2) == 3

    def test_ties_count_as_exceedances(self):
        assert besag_clifford_stop_point(1.0, np.array([1.0]), Alternative.GREATER, stop_h=1) == 1

    @pytest.mark.parametrize("stop_h", [0, -2])
    def test_h_below_one_is_refused(self, stop_h):
        with pytest.raises(ValueError, match="stop_h"):
            besag_clifford_stop_point(1.0, np.array([2.0]), Alternative.GREATER, stop_h=stop_h)


class TestBesagCliffordPValue:
    """E.14/E.15 (GP4): stopped at L with h exceedances, p = h / L (L counted
    over valid replicates, DG2); otherwise p = (g + 1) / (R + 1), the
    unmodified primitive."""

    def test_early_stop_reports_h_over_l(self):
        null_stats = np.array([0.1, 2.0, 0.3, 5.0, 0.2, 3.0, 4.0, 0.0, 0.0, 0.0])
        result = besag_clifford_p_value(1.0, null_stats, Alternative.GREATER, stop_h=2, n_planned=10)
        assert isinstance(result, SequentialResamplingPValue)
        assert result.stop_reached is True
        assert result.p_value == 2 / 4
        assert result.n_better == 2
        assert result.n_valid == 4
        assert result.n_attempted == 4
        assert result.stop_h == 2
        assert result.p_min == 1 / 5

    def test_invalid_replicates_leave_the_denominator_but_count_as_attempted(self):
        null_stats = np.array([np.nan, 2.0, 0.3, np.nan, 3.0])
        result = besag_clifford_p_value(1.0, null_stats, Alternative.GREATER, stop_h=2, n_planned=9)
        assert result.n_attempted == 5
        assert result.n_valid == 3
        assert result.p_value == 2 / 3

    def test_replicates_computed_past_the_stop_point_are_ignored(self):
        """A device chunk may score replicates beyond L; the result is the
        sequential procedure's, whatever the chunk size."""
        null_stats = np.array([0.1, 2.0, 3.0, 9.0, 9.0, 9.0])
        exact = besag_clifford_p_value(1.0, null_stats[:3], Alternative.GREATER, stop_h=2, n_planned=50)
        overrun = besag_clifford_p_value(1.0, null_stats, Alternative.GREATER, stop_h=2, n_planned=50)
        assert exact == overrun
        assert overrun.n_attempted == 3

    def test_reaching_h_at_the_last_planned_replicate_still_stops(self):
        null_stats = np.array([0.1, 0.2, 0.3, 2.0])
        result = besag_clifford_p_value(1.0, null_stats, Alternative.GREATER, stop_h=1, n_planned=4)
        assert result.stop_reached is True
        assert result.p_value == 1 / 4

    def test_no_stop_is_the_fixed_r_primitive(self):
        null_stats = np.array([0.1, 2.0, np.nan, 0.3, 0.2])
        result = besag_clifford_p_value(1.0, null_stats, Alternative.GREATER, stop_h=3, n_planned=5)
        fixed = resampling_p_value(1.0, null_stats, Alternative.GREATER, n_attempted=5)
        assert result.stop_reached is False
        assert (result.p_value, result.n_better, result.n_valid, result.n_attempted, result.p_min) == (
            fixed.p_value,
            fixed.n_better,
            fixed.n_valid,
            fixed.n_attempted,
            fixed.p_min,
        )
        assert result.p_value == 2 / 5

    def test_unstopped_run_must_attempt_every_planned_replicate(self):
        with pytest.raises(ValueError, match="n_planned"):
            besag_clifford_p_value(1.0, np.array([0.1, 0.2]), Alternative.GREATER, stop_h=1, n_planned=5)

    def test_sequential_p_value_is_valid_under_the_null(self):
        """Exchangeable null (observed drawn from the same law as the replicates):
        P(p <= alpha) <= alpha for every alpha, the defining property of a valid
        p-value, while the rule does stop early in most trials."""
        rng = np.random.default_rng(20261001)
        n_trials, n_planned, stop_h = 20000, 99, 5
        draws = rng.standard_normal((n_trials, n_planned + 1))
        results = [
            besag_clifford_p_value(row[0], row[1:], Alternative.GREATER, stop_h=stop_h, n_planned=n_planned)
            for row in draws
        ]
        p_values = np.array([result.p_value for result in results])
        assert np.mean([result.n_attempted < n_planned for result in results]) > 0.8
        for alpha in (0.01, 0.05, 0.1, 0.25, 0.5):
            rejection_rate = np.mean(p_values <= alpha)
            margin = 4 * np.sqrt(alpha * (1 - alpha) / n_trials)
            assert rejection_rate <= alpha + margin, (alpha, rejection_rate)


class TestBesagCliffordCapAtPlanned:
    """JD-02: the stop point is searched only within the first ``n_planned`` replicates."""

    def test_exceedance_past_the_plan_returns_the_fixed_r_result(self):
        # The 2nd exceedance sits at attempted replicate 6, past n_planned=4.
        null_stats = np.array([0.1, 2.0, 0.3, 0.2, 0.4, 3.0, 4.0])
        result = besag_clifford_p_value(1.0, null_stats, Alternative.GREATER, stop_h=2, n_planned=4)
        assert result.stop_reached is False
        assert result.n_attempted == 4
        assert result.n_better == 1
        assert result.p_value == pytest.approx(2 / 5)

    def test_stop_point_is_capped_by_n_planned(self):
        null_stats = np.array([0.1, 2.0, 0.3, 0.2, 0.4, 3.0, 4.0])
        assert besag_clifford_stop_point(1.0, null_stats, Alternative.GREATER, stop_h=2, n_planned=4) is None
        assert besag_clifford_stop_point(1.0, null_stats, Alternative.GREATER, stop_h=2, n_planned=6) == 6
