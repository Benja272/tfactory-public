"""Unit tests for the closed-form geometric sojourn null (DG13, registry item 14).

Replaces the bootstrap-of-max path in `RegimeValidator.test_current_persistence`.
That path resampled the historical duration array WITH replacement and took the
per-resample maximum: a resample drawn from a finite empirical array can never
exceed the sample's own maximum, so any observed duration longer than
max(historical) received p=0.0 mechanically, with no graduation whatsoever
(statistical_validation.py:185-188, closed 2026-08-14 in
docs/STATISTICAL_AUDIT_REVIEW.md item 14).

See openspec/changes/statistical-calibration-audit/tasks.md 8.1-8.6.
"""

import dataclasses

import numpy as np
import pytest

from src.analysis.statistical_validation import (
    GatingStatistic,
    PersistenceTestResult,
    PIIClamp,
    PIISource,
    RegimeValidator,
    SojournVerdict,
    clamp_p_ii,
    geometric_survival,
    max_of_n_survival,
    select_gating_value,
)

_HISTORICAL = [3, 4, 5, 4, 3, 6, 5, 4, 3, 5, 4, 6, 5, 3, 4, 5, 6, 4, 3, 5, 4, 6, 5, 4, 3]  # max = 6, n = 25


class TestClosedFormGeometricSurvival:
    """8.4: hand-computed values fix the survival convention exactly."""

    def test_survival_at_d_equals_1_is_1(self):
        # P(duration >= 1) = 1: every spell lasts at least one bar.
        assert geometric_survival(1, p_ii=0.8) == pytest.approx(1.0)

    def test_survival_hand_computed(self):
        # P(D >= 3) = p_ii ** (3 - 1) = 0.8 ** 2 = 0.64
        assert geometric_survival(3, p_ii=0.8) == pytest.approx(0.64)

    def test_survival_strictly_decreases_with_duration(self):
        values = [geometric_survival(d, p_ii=0.7) for d in range(1, 20)]
        assert all(a > b for a, b in zip(values, values[1:]))

    def test_survival_never_zero_for_a_finite_duration(self):
        # Grades even a very long duration instead of zeroing it (DG13).
        assert geometric_survival(500, p_ii=0.9) > 0.0

    def test_survival_rejects_duration_below_one(self):
        with pytest.raises(ValueError, match="d must be >= 1"):
            geometric_survival(0, p_ii=0.8)

    def test_survival_rejects_p_ii_out_of_range(self):
        with pytest.raises(ValueError, match="p_ii"):
            geometric_survival(3, p_ii=1.0)


class TestMaxOfNSurvival:
    """8.4: hand-computed values for the max-of-n formula."""

    def test_hand_computed(self):
        # S(3) = 0.64 at p_ii=0.8 -> P(max of 5 draws >= 3) = 1 - (1 - 0.64) ** 5
        expected = 1.0 - (1.0 - 0.64) ** 5
        assert max_of_n_survival(3, p_ii=0.8, n=5) == pytest.approx(expected)

    def test_n_equals_1_matches_single_survival(self):
        assert max_of_n_survival(4, p_ii=0.75, n=1) == pytest.approx(geometric_survival(4, p_ii=0.75))

    def test_increases_with_n(self):
        # More opportunities to see a long duration -> a higher probability
        # (DG13 "selection context" is always >= the single-regime number).
        single_opportunity = max_of_n_survival(10, p_ii=0.8, n=1)
        many_opportunities = max_of_n_survival(10, p_ii=0.8, n=50)
        assert many_opportunities > single_opportunity

    def test_rejects_n_below_one(self):
        with pytest.raises(ValueError, match="n must be"):
            max_of_n_survival(3, p_ii=0.8, n=0)


class TestUnprecedentedDurationIsGraded:
    """8.1: DG13 scenario 'Unprecedented duration is graded, not zeroed'."""

    def test_duration_far_beyond_historical_max_is_not_zeroed(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        # max(_HISTORICAL) = 6; ask about a duration nobody in the sample ever reached.
        result = validator.test_current_persistence(current_duration=50, historical_durations=_HISTORICAL)

        assert result.p_value > 0.0, (
            f"p_value={result.p_value} is exactly zero for an unprecedented duration "
            "-- the bootstrap-of-max mechanism is still active"
        )
        assert np.isfinite(result.p_value)
        assert result.sojourn_null.single_survival > 0.0
        assert np.isfinite(result.sojourn_null.single_survival)


class TestSelectionContextAccompaniesTheNumber:
    """8.2: DG13 scenario 'Selection context accompanies the number'."""

    def test_result_reports_both_survival_numbers(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL)

        sojourn = result.sojourn_null
        assert sojourn.single_survival == pytest.approx(geometric_survival(8, sojourn.p_ii))
        assert sojourn.max_of_n_survival == pytest.approx(max_of_n_survival(8, sojourn.p_ii, sojourn.n_spells))
        # The multiplicity-adjusted number is never smaller than the single-regime number.
        assert sojourn.max_of_n_survival >= sojourn.single_survival
        assert sojourn.n_spells == len(_HISTORICAL)

    def test_verdict_is_one_of_the_two_typed_outcomes(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=50, historical_durations=_HISTORICAL)
        assert result.sojourn_null.verdict in (SojournVerdict.SIGNIFICANT, SojournVerdict.NOT_SIGNIFICANT)


class TestPIISource:
    """8.5: p_ii sourced from the HMM diagonal when supplied; MLE fallback otherwise."""

    def test_explicit_p_ii_is_recorded_as_hmm_source(self):
        validator = RegimeValidator(n_bootstrap=200)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL, p_ii=0.82)

        assert result.sojourn_null.pii_source is PIISource.HMM_TRANSITION_MATRIX
        assert result.sojourn_null.p_ii == pytest.approx(0.82)

    def test_missing_p_ii_falls_back_to_mle_and_is_recorded(self):
        validator = RegimeValidator(n_bootstrap=200)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL)

        assert result.sojourn_null.pii_source is PIISource.MLE_FALLBACK
        # Laplace (add-one) smoothed MLE in sufficient-statistic form:
        # (sum(d - 1) + 1) / (sum(d) + 2). See TestMLEFallbackNeverProducesAMechanicalZero.
        total_bars = float(np.sum(_HISTORICAL))
        continuations = total_bars - len(_HISTORICAL)
        expected_p_ii = (continuations + 1.0) / (total_bars + 2.0)
        assert result.sojourn_null.p_ii == pytest.approx(expected_p_ii)

    def test_p_ii_out_of_range_is_rejected(self):
        validator = RegimeValidator(n_bootstrap=200)
        with pytest.raises(ValueError, match="p_ii"):
            validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL, p_ii=1.7)

    def test_regime_persistence_sources_p_ii_from_transmat_diagonal(self):
        """`test_current_regime_persistence` must read p_ii from
        `regime_result.fitted_model.transmat_[state, state]` (D7) rather than
        falling back to the MLE-on-observed-durations path."""
        from src.analysis.regime_detection import RegimeAnalysisResult

        class _FakeFittedModel:
            transmat_ = np.array([[0.9, 0.1], [0.2, 0.8]])

        # 12 state-0 runs of length 3, separated by state-1 runs of length 2;
        # ends on state 1, so the last completed state-0 run becomes "current"
        # and the other 11 remain historical (>= 10 required).
        segments = []
        for _ in range(12):
            segments += [0, 0, 0, 1, 1]
        hidden_states = np.array(segments)

        regime_result = RegimeAnalysisResult(
            asset_symbol="TEST",
            timeframe="1d",
            analysis_period=("2020-01-01", "2020-12-31"),
            fitted_model=_FakeFittedModel(),
            hidden_states=hidden_states,
            state_labels={0: "state_0", 1: "state_1"},
            current_state=0,
            current_state_label="state_0",
            model_selection_results={},
            selected_n_states=2,
            feature_names=["f"],
            features_scaled=True,
        )

        validator = RegimeValidator(n_bootstrap=200)
        result = validator.test_current_regime_persistence(regime_result, ohlc_data=None, test_state=0)

        assert result.sojourn_null.pii_source is PIISource.HMM_TRANSITION_MATRIX
        assert result.sojourn_null.p_ii == pytest.approx(0.9)


class TestBootstrapOfMaxDeleted:
    """8.6: the inconsistent bootstrap-of-max path and its field are gone."""

    def test_persistence_result_has_no_bootstrap_distribution_field(self):
        field_names = {f.name for f in dataclasses.fields(PersistenceTestResult)}
        assert "bootstrap_distribution" not in field_names
        assert "sojourn_null" in field_names
        assert "percentile_rank" in field_names  # descriptive percentile rank is kept

    def test_percentile_rank_is_still_computed(self):
        validator = RegimeValidator(n_bootstrap=200)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL)
        assert 0.0 <= result.percentile_rank <= 100.0


class TestMultipleTestingCorrectionMethodIsTraceable:
    """Judgment-day FIX 2: `validate_multiple_indicators` switched from
    Romano-Wolf (needs bootstrap null distributions, the sole producer of
    which -- bootstrap-of-max -- was deleted in 8.6) to Benjamini-Hochberg FDR
    over the closed-form sojourn p-values. `RegimeValidationResult` must
    record WHICH correction ran, not bury the choice in an unlabeled call.
    """

    def test_correction_method_is_recorded_as_fdr_bh(self):
        validator = RegimeValidator(n_bootstrap=200)
        current_regimes = {"ind1": {"bull": 8}, "ind2": {"bear": 7}}
        historical_regimes = {"ind1": {"bull": _HISTORICAL}, "ind2": {"bear": _HISTORICAL}}

        result = validator.validate_multiple_indicators(current_regimes, historical_regimes)

        assert result.correction_method == "fdr_bh"


class TestGatingStatisticIsStated:
    """Pre-merge finding 1: the result object must STATE which of the two
    survival numbers actually drives ``p_value`` / ``is_significant``.

    ``single_survival`` and ``max_of_n_survival`` are both reported, but only
    one is the gate. Leaving that implicit is what let the P8 calibration study
    measure ``max_of_n_survival`` while production gated on ``single_survival``.
    """

    def test_result_states_the_gating_statistic(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL)

        sojourn = result.sojourn_null
        assert sojourn.gating_statistic is GatingStatistic.SINGLE_SURVIVAL
        assert sojourn.gating_value == pytest.approx(sojourn.single_survival)
        assert sojourn.gating_value == pytest.approx(result.p_value)

    def test_verdict_follows_the_gating_value_not_the_selection_context(self):
        """A case where the two numbers straddle alpha: p_ii=0.72, d=11 gives
        single_survival=0.72**10=0.0374 (< alpha) but max_of_n over 25 spells
        =0.614 (>> alpha). The verdict must follow the GATING number."""
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=11, historical_durations=_HISTORICAL, p_ii=0.72)

        sojourn = result.sojourn_null
        assert sojourn.single_survival == pytest.approx(0.72**10)
        assert sojourn.single_survival < 0.05
        assert sojourn.max_of_n_survival > 0.05
        assert sojourn.verdict is SojournVerdict.SIGNIFICANT
        assert result.is_significant is True
        assert sojourn.gating_value == pytest.approx(sojourn.single_survival)

    def test_gating_value_selection_is_a_pure_function_of_the_label(self):
        assert select_gating_value(GatingStatistic.SINGLE_SURVIVAL, 0.01, 0.9) == pytest.approx(0.01)
        assert select_gating_value(GatingStatistic.MAX_OF_N_SURVIVAL, 0.01, 0.9) == pytest.approx(0.9)


class TestMLEFallbackNeverProducesAMechanicalZero:
    """Pre-merge finding 2: the unsmoothed MLE returned p_ii=0.0 when every
    historical duration was 1, and geometric_survival(d>1, 0.0) == 0.0 EXACTLY
    -- the p=0 defect this phase exists to remove, re-entering through the
    fallback estimator. Laplace (add-one) smoothing makes the estimate strictly
    interior by construction.
    """

    def test_all_unit_durations_do_not_zero_the_p_value(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        all_ones = [1] * 25  # sum(d) = 25, sum(d - 1) = 0 -> unsmoothed MLE p_ii = 0.0

        result = validator.test_current_persistence(current_duration=4, historical_durations=all_ones)

        assert result.sojourn_null.pii_source is PIISource.MLE_FALLBACK
        assert result.sojourn_null.p_ii > 0.0, "MLE fallback collapsed to a degenerate p_ii=0"
        assert result.p_value > 0.0, "mechanical p=0.0 is back via the MLE fallback"
        assert np.isfinite(result.p_value)

    def test_laplace_smoothed_estimate_is_hand_computed_on_unit_durations(self):
        # (sum(d - 1) + 1) / (sum(d) + 2) = (0 + 1) / (25 + 2) = 1/27
        validator = RegimeValidator(n_bootstrap=200)
        result = validator.test_current_persistence(current_duration=4, historical_durations=[1] * 25)
        assert result.sojourn_null.p_ii == pytest.approx(1.0 / 27.0)

    def test_laplace_smoothed_estimate_is_hand_computed_on_varied_durations(self):
        # sum(_HISTORICAL) = 109 over 25 spells -> (109 - 25 + 1) / (109 + 2) = 85/111
        validator = RegimeValidator(n_bootstrap=200)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL)
        assert result.sojourn_null.p_ii == pytest.approx(85.0 / 111.0)

    def test_smoothed_estimate_stays_close_to_the_unsmoothed_mle_for_real_data(self):
        """Smoothing must fix the degenerate corner without moving a
        well-populated estimate materially (85/111 vs the raw 84/109)."""
        raw_mle = 84.0 / 109.0
        validator = RegimeValidator(n_bootstrap=200)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL)
        assert abs(result.sojourn_null.p_ii - raw_mle) < 0.01


class TestNearAbsorbingPIIDegradesInsteadOfCrashing:
    """Pre-merge finding 3: the HMM transition-matrix diagonal was read
    unguarded, and geometric_survival rejects p_ii >= 1.0 with ValueError, so a
    near-absorbing fitted state CRASHED the persistence test. It must degrade to
    an uninformative (never-significant) verdict, with the clamp recorded.
    """

    def test_p_ii_of_exactly_one_is_clamped_not_raised(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL, p_ii=1.0)

        sojourn = result.sojourn_null
        assert sojourn.pii_clamp is PIIClamp.CLAMPED_TO_CEILING
        assert sojourn.p_ii_raw == 1.0
        assert sojourn.p_ii < 1.0
        # An absorbing state persisting is not surprising: p -> 1, never significant.
        assert result.p_value == pytest.approx(1.0)
        assert result.is_significant is False

    def test_p_ii_of_exactly_zero_is_clamped_to_the_floor(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL, p_ii=0.0)

        sojourn = result.sojourn_null
        assert sojourn.pii_clamp is PIIClamp.CLAMPED_TO_FLOOR
        assert sojourn.p_ii_raw == 0.0
        assert sojourn.p_ii > 0.0
        assert result.p_value > 0.0, "p_ii=0 reintroduced an exact-zero p-value"

    def test_interior_p_ii_records_no_clamp(self):
        validator = RegimeValidator(n_bootstrap=200)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL, p_ii=0.82)

        assert result.sojourn_null.pii_clamp is PIIClamp.NONE
        assert result.sojourn_null.p_ii == pytest.approx(0.82)
        assert result.sojourn_null.p_ii_raw == pytest.approx(0.82)

    def test_p_ii_above_one_is_still_rejected(self):
        validator = RegimeValidator(n_bootstrap=200)
        with pytest.raises(ValueError, match="p_ii"):
            validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL, p_ii=1.5)

    def test_negative_p_ii_is_still_rejected(self):
        validator = RegimeValidator(n_bootstrap=200)
        with pytest.raises(ValueError, match="p_ii"):
            validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL, p_ii=-0.1)

    def test_clamp_helper_is_a_pure_function(self):
        assert clamp_p_ii(0.5) == (0.5, PIIClamp.NONE)
        clamped_high, flag_high = clamp_p_ii(1.0)
        assert flag_high is PIIClamp.CLAMPED_TO_CEILING
        assert 0.0 < clamped_high < 1.0
        clamped_low, flag_low = clamp_p_ii(0.0)
        assert flag_low is PIIClamp.CLAMPED_TO_FLOOR
        assert 0.0 < clamped_low < 1.0

    def test_absorbing_transmat_diagonal_degrades_through_the_regime_entry_point(self):
        """The production entry point reads transmat_[s, s] directly; a fitted
        model with an absorbing state must produce a result, not an exception."""
        from src.analysis.regime_detection import RegimeAnalysisResult

        class _AbsorbingFittedModel:
            transmat_ = np.array([[1.0, 0.0], [0.2, 0.8]])

        segments = []
        for _ in range(12):
            segments += [0, 0, 0, 1, 1]
        hidden_states = np.array(segments)

        regime_result = RegimeAnalysisResult(
            asset_symbol="TEST",
            timeframe="1d",
            analysis_period=("2020-01-01", "2020-12-31"),
            fitted_model=_AbsorbingFittedModel(),
            hidden_states=hidden_states,
            state_labels={0: "state_0", 1: "state_1"},
            current_state=0,
            current_state_label="state_0",
            model_selection_results={},
            selected_n_states=2,
            feature_names=["f"],
            features_scaled=True,
        )

        validator = RegimeValidator(n_bootstrap=200)
        result = validator.test_current_regime_persistence(regime_result, ohlc_data=None, test_state=0)

        assert result.sojourn_null.pii_clamp is PIIClamp.CLAMPED_TO_CEILING
        assert result.sojourn_null.p_ii_raw == 1.0
        assert result.is_significant is False


class TestAlgoTokenBumpedForTheChangedNull:
    """EC4/D3: `register_algo_token` must be bumped whenever the algorithm's
    cached OUTPUT would change for the SAME inputs. The Laplace-smoothed MLE
    fallback changes the p-value of every cached MLE-sourced sojourn test
    (0.7706 -> 0.7658 on `_HISTORICAL`, and 0.0 -> strictly positive on
    all-unit durations), so a stale `geometric_v1` token would let poisoned
    cache entries survive.
    """

    def test_sojourn_null_token_is_registered_at_the_bumped_version(self):
        from src.core.cache.algo_registry import registered_tokens

        tokens = {token.name: token.version for token in registered_tokens()}
        assert tokens["sojourn_null"] == "geometric_v2"
