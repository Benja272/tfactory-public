"""RED/GREEN tests for the resampling p-value primitive (DG1, DG2, registry items 1/16).

See ``openspec/changes/statistical-calibration-audit/tasks.md`` 2.1-2.2.
"""

import numpy as np
import pytest

from src.simulation.resampling import Alternative, ResamplingPValue, resampling_p_value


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
