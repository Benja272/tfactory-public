"""Unit tests for the closed-form geometric sojourn null (DG13, registry item 14).

Replaces the bootstrap-of-max path in `RegimeValidator.test_current_persistence`.
That path resampled the historical duration array WITH replacement and took the
per-resample maximum: a resample drawn from a finite empirical array can never
exceed the sample's own maximum, so any observed duration longer than
max(historical) received p=0.0 mechanically, with no graduation whatsoever
(statistical_validation.py:185-188, closed 2026-08-14 as item 14 of the
statistical audit registry).

See openspec/changes/statistical-calibration-audit/tasks.md 8.1-8.6.
"""

import dataclasses
import warnings

import numpy as np
import pytest

from src.analysis.regime_detection import RegimeAnalysisResult
from src.analysis.statistical_validation import (
    GatingStatistic,
    PersistenceTestResult,
    PIIClamp,
    PIISmoothing,
    PIISource,
    RegimeValidator,
    SojournVerdict,
    clamp_p_ii,
    geometric_survival,
    max_of_n_survival,
    select_gating_value,
)
from src.core.cache.algo_registry import registered_tokens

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
        """Judgment-day round 1, finding 1: the floor clamp is recorded, and the
        result degrades to NOT-VALIDATABLE rather than producing a number.

        Superseded expectation: this test previously asserted `p_value > 0.0`,
        which the floor clamp satisfied with `1e-9 ** (d - 1)` -- a number so
        small that it is ALWAYS below alpha, i.e. mechanically significant. See
        `TestFloorClampDegradesInsteadOfManufacturingSignificance`.
        """
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL, p_ii=0.0)

        sojourn = result.sojourn_null
        assert sojourn.pii_clamp is PIIClamp.CLAMPED_TO_FLOOR
        assert sojourn.p_ii_raw == 0.0
        assert sojourn.verdict is SojournVerdict.NOT_VALIDATABLE
        assert np.isnan(result.p_value)
        assert result.is_significant is False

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

    v2 -> v3 (judgment-day rounds 1 and 2) changes the output again for
    identical inputs: a floor-clamped p_ii now yields a NaN p-value and
    `SojournVerdict.NOT_VALIDATABLE` where v2 returned a mechanically
    significant one, `p_ii_raw` carries the unsmoothed estimate, and a
    zero-spread history yields a NaN effect size and a NaN power where v2
    returned inf and 0.95.
    """

    def test_sojourn_null_token_is_registered_at_the_bumped_version(self):
        tokens = {token.name: token.version for token in registered_tokens()}
        assert tokens["sojourn_null"] == "geometric_v3"


class TestFloorClampDegradesInsteadOfManufacturingSignificance:
    """Judgment-day round 1, finding 1: the floor clamp must degrade like the
    ceiling does, not manufacture a verdict.

    `p_ii = 0.0` (a fitted state that never repeats) used to be clamped to
    `_P_II_EPSILON = 1e-9` and then EVALUATED: `geometric_survival(8, 1e-9)` is
    about 1e-63, so every floor-clamped result came back SIGNIFICANT no matter
    what the duration was -- the mechanical-verdict defect this phase exists to
    remove, wearing the clamp's clothes. Worse, `1e-9 ** (d - 1)` underflows to
    EXACTLY 0.0 in float64 from d = 37 on, so the "no p-value is ever
    mechanically 0" invariant was false as written.

    The ceiling clamp already degrades honestly (p -> 1, never significant). The
    floor must degrade too: the geometric null is not evaluable at p_ii = 0, so
    there is no p-value to report.
    """

    @pytest.mark.parametrize("duration", [8, 40])
    def test_floor_clamped_result_is_never_significant(self, duration):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(
            current_duration=duration, historical_durations=_HISTORICAL, p_ii=0.0
        )

        assert result.is_significant is False, (
            f"p_ii=0.0 at d={duration} produced a SIGNIFICANT verdict: the floor clamp "
            "is manufacturing significance out of a degenerate estimate"
        )
        assert np.isnan(result.p_value), f"p_ii=0.0 at d={duration} reported p_value={result.p_value} as if measured"

    @pytest.mark.parametrize("duration", [8, 40])
    def test_floor_clamped_result_records_the_clamp_and_a_typed_degraded_verdict(self, duration):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        sojourn = validator.test_current_persistence(
            current_duration=duration, historical_durations=_HISTORICAL, p_ii=0.0
        ).sojourn_null

        assert sojourn.pii_clamp is PIIClamp.CLAMPED_TO_FLOOR
        assert sojourn.p_ii_raw == 0.0
        assert sojourn.verdict is SojournVerdict.NOT_VALIDATABLE

    @pytest.mark.parametrize("duration", [8, 40])
    def test_floor_clamped_survival_numbers_are_not_reported_as_measured(self, duration):
        """Both survival numbers must be NaN, not a subnormal artefact of 1e-9."""
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        sojourn = validator.test_current_persistence(
            current_duration=duration, historical_durations=_HISTORICAL, p_ii=0.0
        ).sojourn_null

        assert np.isnan(sojourn.single_survival)
        assert np.isnan(sojourn.max_of_n_survival)
        assert np.isnan(sojourn.gating_value)

    def test_geometric_survival_underflows_at_the_floor_which_is_why_it_is_not_evaluated(self):
        """Pins the numerical fact that motivates the degradation: at the clamp
        floor the closed form is not merely tiny, it is exactly zero in float64.
        """
        assert geometric_survival(40, p_ii=1e-9) == 0.0
        assert geometric_survival(8, p_ii=1e-9) < 1e-60


class TestRawVersusSmoothedPIIAreBothRecorded:
    """Judgment-day round 1, finding 2: `p_ii_raw` must be the estimate BEFORE
    Laplace smoothing.

    `_mle_p_ii_from_durations` returned the smoothed value and that value was
    stored as `p_ii_raw`, so the smoothing was invisible: `p_ii_raw == p_ii` on
    every MLE-sourced result and no consumer could tell the transmat path
    (unsmoothed) from the MLE path (smoothed).
    """

    def test_mle_path_records_the_unsmoothed_estimate_as_raw(self):
        # sum(_HISTORICAL) = 109 over 25 spells -> raw MLE = (109 - 25) / 109 = 84/109.
        validator = RegimeValidator(n_bootstrap=200)
        sojourn = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL).sojourn_null

        assert sojourn.p_ii_raw == pytest.approx(84.0 / 109.0)
        assert sojourn.p_ii == pytest.approx(85.0 / 111.0)
        assert sojourn.p_ii_raw != pytest.approx(sojourn.p_ii)

    def test_mle_path_is_typed_as_laplace_smoothed(self):
        validator = RegimeValidator(n_bootstrap=200)
        sojourn = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL).sojourn_null

        assert sojourn.p_ii_smoothing is PIISmoothing.LAPLACE_ADD_ONE

    def test_transmat_path_is_typed_as_unsmoothed(self):
        validator = RegimeValidator(n_bootstrap=200)
        sojourn = validator.test_current_persistence(
            current_duration=8, historical_durations=_HISTORICAL, p_ii=0.82
        ).sojourn_null

        assert sojourn.p_ii_smoothing is PIISmoothing.NONE
        assert sojourn.p_ii_raw == pytest.approx(0.82)
        assert sojourn.p_ii == pytest.approx(0.82)

    def test_raw_mle_on_all_unit_durations_is_the_degenerate_zero_smoothing_repairs(self):
        validator = RegimeValidator(n_bootstrap=200)
        sojourn = validator.test_current_persistence(current_duration=4, historical_durations=[1] * 25).sojourn_null

        assert sojourn.p_ii_raw == 0.0, "the raw MLE must be reported as the degenerate 0.0 it is"
        assert sojourn.p_ii == pytest.approx(1.0 / 27.0), "the working value must be the smoothed one"
        assert sojourn.pii_clamp is PIIClamp.NONE, "smoothing already moved it off the boundary; no clamp needed"

    def test_method_used_names_the_smoothing(self):
        validator = RegimeValidator(n_bootstrap=200)
        smoothed = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL)
        unsmoothed = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL, p_ii=0.82)

        assert "smoothing=laplace_add_one" in smoothed.method_used
        assert "smoothing=none" in unsmoothed.method_used


class TestLaplaceSmoothingDirectionIsAntiConservativeAboveOneHalf:
    """Judgment-day round 1, finding 2: the DIRECTION of the smoothing must be
    documented and pinned, not just its existence.

    Add-one smoothing pulls an estimate TOWARDS 1/2. Regime persistence lives
    above 1/2, so smoothing pulls p_ii DOWN, which makes the survival
    `p_ii ** (d - 1)` SMALLER and therefore produces MORE rejections. The
    smoothing is a conservative repair of the degenerate corner and an
    ANTI-conservative nudge everywhere else; it can flip a verdict.
    """

    def test_smoothing_pulls_p_ii_down_and_the_p_value_down_with_it(self):
        # historical = ten spells of length 5: sum(d) = 50, sum(d - 1) = 40.
        # raw MLE     = 40 / 50 = 0.8      -> S(14) = 0.8 ** 13     = 0.05498 (> alpha)
        # smoothed    = 41 / 52 = 0.78846  -> S(14) = 0.78846 ** 13 = 0.04551 (< alpha)
        historical = [5] * 10
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=14, historical_durations=historical)
        sojourn = result.sojourn_null

        assert sojourn.p_ii_raw == pytest.approx(0.8)
        assert sojourn.p_ii == pytest.approx(41.0 / 52.0)
        assert sojourn.p_ii < sojourn.p_ii_raw, "add-one smoothing must pull a p_ii above 1/2 DOWNWARDS"

        p_value_at_raw = geometric_survival(14, sojourn.p_ii_raw)
        assert p_value_at_raw == pytest.approx(0.054976, abs=1e-5)
        assert result.p_value == pytest.approx(0.045514, abs=1e-5)
        assert result.p_value < p_value_at_raw, "smoothing below 1/2-side must shrink the survival"

    def test_the_direction_can_flip_the_verdict_towards_significance(self):
        historical = [5] * 10
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=14, historical_durations=historical)

        assert geometric_survival(14, result.sojourn_null.p_ii_raw) > 0.05
        assert result.is_significant is True, (
            "the smoothed estimate rejects where the raw MLE would not -- the anti-conservative "
            "direction the fallback is documented to carry"
        )


class TestSignificantIndicatorsUseRejectedIndicesNotABooleanMask:
    """Judgment-day round 1, finding 4 (pre-existing CRITICAL).

    `MultipleTestingResult.rejected_hypotheses` is a `List[int]` of REJECTED
    INDICES (`src/simulation/romano_wolf.py:27`, produced by
    `list(np.where(...)[0])`), not a per-hypothesis boolean mask. Zipping it
    against `test_descriptions` and filtering on truthiness therefore:
      * pairs description k with the k-th REJECTED INDEX (wrong indicator),
      * silently drops hypothesis index 0 whenever it is rejected (0 is falsy),
      * mis-counts `significant_indicators`, which drives `risk_level`.
    """

    # p_ii = 0.72 at d = 20 gives S = 0.72 ** 19 = 0.00195 (rejected under BH at
    # alpha = 0.05); p_ii = 0.9 at d = 2 gives S = 0.9 (never rejected).
    _REJECTING = (0.72, 20)
    _NOT_REJECTING = (0.9, 2)

    def _run(self, first, second):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        current_regimes = {"rsi_regime": {"bull_run": first[1]}, "atr_regime": {"bear_run": second[1]}}
        historical_regimes = {"rsi_regime": {"bull_run": _HISTORICAL}, "atr_regime": {"bear_run": _HISTORICAL}}
        p_ii_by_state = {"rsi_regime": {"bull_run": first[0]}, "atr_regime": {"bear_run": second[0]}}
        return validator.validate_multiple_indicators(current_regimes, historical_regimes, p_ii_by_state=p_ii_by_state)

    def test_only_index_zero_rejected_is_not_dropped(self):
        """Index 0 is falsy: the boolean-mask reading discards it entirely."""
        result = self._run(self._REJECTING, self._NOT_REJECTING)

        assert result.correction_method == "fdr_bh"
        assert result.significant_indicators == ["rsi_regime_bull_run"]

    def test_only_index_one_rejected_names_the_right_hypothesis(self):
        """The boolean-mask reading zips rejected index [1] against description
        0 and reports the FIRST hypothesis as significant -- the wrong one."""
        result = self._run(self._NOT_REJECTING, self._REJECTING)

        assert result.significant_indicators == ["atr_regime_bear_run"]

    def test_both_rejected_reports_both(self):
        result = self._run(self._REJECTING, self._REJECTING)

        assert sorted(result.significant_indicators) == ["atr_regime_bear_run", "rsi_regime_bull_run"]

    def test_description_with_underscores_is_not_truncated(self):
        """`desc.split("_")[0]` turned "rsi_regime_bull_run" into "rsi"."""
        result = self._run(self._REJECTING, self._NOT_REJECTING)

        assert "rsi" not in result.significant_indicators

    def test_single_test_path_also_reports_the_full_description(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.validate_multiple_indicators(
            {"rsi_regime": {"bull_run": 20}},
            {"rsi_regime": {"bull_run": _HISTORICAL}},
            p_ii_by_state={"rsi_regime": {"bull_run": 0.72}},
        )

        assert result.correction_method == "none_single_test"
        assert result.significant_indicators == ["rsi_regime_bull_run"]


def _regime_result_with_transmat(transmat: np.ndarray) -> RegimeAnalysisResult:
    """Twenty-five state-0 runs of length 3 separated by state-1 runs of length 2.

    The path ends inside a state-1 run, so state_1 is the ongoing regime with 24
    completed spells behind it -- above `test_current_persistence`'s minimum of
    10 and above `BootstrapEngine.resample`'s minimum of 20, which
    `validate_multiple_indicators` also exercises for the confidence intervals.
    """
    segments = []
    for _ in range(25):
        segments += [0, 0, 0, 1, 1]

    return RegimeAnalysisResult(
        asset_symbol="TEST",
        timeframe="1d",
        analysis_period=("2020-01-01", "2020-12-31"),
        fitted_model=type("_FittedModel", (), {"transmat_": transmat}),
        hidden_states=np.array(segments),
        state_labels={0: "state_0", 1: "state_1"},
        current_state=1,
        current_state_label="state_1",
        model_selection_results={},
        selected_n_states=2,
        feature_names=["f"],
        features_scaled=True,
    )


class TestValidateRegimeResultHonoursD7:
    """Judgment-day round 1, finding 5: `validate_regime_result` fitted an HMM,
    then threw its transition matrix away.

    `validate_multiple_indicators` never passed `p_ii`, so every test reached
    through `validate_regime_result` took the MLE-on-observed-durations fallback
    -- the path D7 marks as circular and anti-conservative and licenses only
    when no fitted model exists. A fitted model existed the whole time.
    """

    def test_p_ii_comes_from_the_fitted_transition_matrix(self):
        regime_result = _regime_result_with_transmat(np.array([[0.9, 0.1], [0.2, 0.8]]))
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)

        validation = validator.validate_regime_result(regime_result, ohlc_data=None)
        sojourn = validation.persistence_tests["regime"]["state_1"].sojourn_null

        assert sojourn.pii_source is PIISource.HMM_TRANSITION_MATRIX
        assert sojourn.p_ii == pytest.approx(0.8)
        assert sojourn.p_ii_smoothing is PIISmoothing.NONE

    def test_the_diagonal_used_is_the_one_of_the_tested_state(self):
        """State 1 is the ongoing regime, so transmat_[1, 1] must be read -- not
        transmat_[0, 0], which a state-index mix-up would silently pick up."""
        regime_result = _regime_result_with_transmat(np.array([[0.45, 0.55], [0.2, 0.8]]))
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)

        validation = validator.validate_regime_result(regime_result, ohlc_data=None)
        sojourn = validation.persistence_tests["regime"]["state_1"].sojourn_null

        assert sojourn.p_ii == pytest.approx(0.8)


class TestEffectSizeOnAZeroVarianceHistory:
    """Judgment-day round 1, finding 6: `(current - mean) / std` divided by zero
    whenever every historical duration was identical, emitting a
    `RuntimeWarning` and yielding `inf` (or `nan` when current == mean).
    """

    def test_effect_size_is_nan_and_no_runtime_warning_is_emitted(self):
        historical = [5] * 10  # std == 0 exactly
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = validator.test_current_persistence(current_duration=14, historical_durations=historical)

        assert np.isnan(result.effect_size), (
            "a zero-variance history has no scale to standardise against; the effect size is undefined, not infinite"
        )

    def test_effect_size_is_still_computed_when_the_history_varies(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL)

        assert np.isfinite(result.effect_size)
        assert result.effect_size > 0.0


class TestSelectGatingValueRejectsAnUnknownLabel:
    """Judgment-day round 1, finding 6: the selector fell through to
    `max_of_n` for anything that was not `SINGLE_SURVIVAL`, so a future third
    `GatingStatistic` member would be silently gated on the wrong number.
    """

    def test_unknown_gating_statistic_raises(self):
        with pytest.raises(ValueError, match="gating statistic"):
            select_gating_value("single_survival", 0.01, 0.9)


class TestNotValidatableTestsAreNotMembersOfTheTestedFamily:
    """Judgment-day round 2, finding 1 (CRITICAL): a NOT_VALIDATABLE test used
    to be pushed into the Benjamini-Hochberg input as a NaN p-value.

    `scipy.stats.false_discovery_control` raises
    `ValueError("ps must include only numbers between 0 and 1")` on a NaN, and
    the local `except (AttributeError, TypeError)` in
    `BenjaminiHochbergFDR.fdr_procedure` does not catch a `ValueError` -- so any
    fitted state whose transition-matrix diagonal sat on the degenerate floor
    crashed the whole multi-indicator validation.

    The crash fix and the statistically correct move coincide: a hypothesis the
    null could not evaluate is not a MEMBER of the tested family. It is dropped
    from the correction, reported explicitly on
    `RegimeValidationResult.not_validatable_tests` so it is never silently lost,
    and excluded from the risk assessment's denominators because it is not a
    measurement.
    """

    _REJECTING = (0.72, 20)  # S = 0.72 ** 19 = 0.00195
    _NOT_REJECTING = (0.9, 2)  # S = 0.9
    _CLAMPED = (0.0, 20)  # floor clamp -> SojournVerdict.NOT_VALIDATABLE, p = NaN

    @staticmethod
    def _run(pairs):
        """`pairs` is an ordered list of (indicator, state, (p_ii, duration))."""
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        current_regimes = {indicator: {state: spec[1]} for indicator, state, spec in pairs}
        historical_regimes = {indicator: {state: _HISTORICAL} for indicator, state, _ in pairs}
        p_ii_by_state = {indicator: {state: spec[0]} for indicator, state, spec in pairs}
        return validator.validate_multiple_indicators(current_regimes, historical_regimes, p_ii_by_state=p_ii_by_state)

    def test_one_clamped_of_two_leaves_a_single_evaluable_test(self):
        """Two pairs, one degenerate: the family has ONE member left, so the
        single-test path runs and Benjamini-Hochberg is not applicable."""
        result = self._run(
            [
                ("rsi_regime", "bull_run", self._CLAMPED),
                ("atr_regime", "bear_run", self._NOT_REJECTING),
            ]
        )

        assert result.correction_method == "none_single_test"
        assert result.not_validatable_tests == ["rsi_regime_bull_run"]
        assert result.significant_indicators == []

    def test_the_clamped_test_is_still_reported_never_silently_dropped(self):
        result = self._run(
            [
                ("rsi_regime", "bull_run", self._CLAMPED),
                ("atr_regime", "bear_run", self._REJECTING),
            ]
        )

        assert result.not_validatable_tests == ["rsi_regime_bull_run"]
        assert "bull_run" in result.persistence_tests["rsi_regime"]
        degraded = result.persistence_tests["rsi_regime"]["bull_run"]
        assert degraded.sojourn_null.verdict is SojournVerdict.NOT_VALIDATABLE
        assert np.isnan(degraded.p_value)

    def test_bh_runs_over_the_evaluable_subset_and_names_the_right_hypothesis(self):
        """Three pairs with the degenerate one FIRST: the rejected subset index
        must be mapped back through the subset's own index array. Reading the
        subset index as a full-family index would name the not-rejecting
        hypothesis instead."""
        result = self._run(
            [
                ("vol_regime", "flat_run", self._CLAMPED),
                ("atr_regime", "bear_run", self._NOT_REJECTING),
                ("rsi_regime", "bull_run", self._REJECTING),
            ]
        )

        assert result.correction_method == "fdr_bh"
        assert result.not_validatable_tests == ["vol_regime_flat_run"]
        assert result.significant_indicators == ["rsi_regime_bull_run"]

    def test_bh_subset_also_works_with_the_degenerate_test_last(self):
        result = self._run(
            [
                ("rsi_regime", "bull_run", self._REJECTING),
                ("atr_regime", "bear_run", self._NOT_REJECTING),
                ("vol_regime", "flat_run", self._CLAMPED),
            ]
        )

        assert result.correction_method == "fdr_bh"
        assert result.not_validatable_tests == ["vol_regime_flat_run"]
        assert result.significant_indicators == ["rsi_regime_bull_run"]

    def test_every_test_clamped_leaves_an_empty_family_without_dividing_by_zero(self):
        result = self._run(
            [
                ("rsi_regime", "bull_run", self._CLAMPED),
                ("atr_regime", "bear_run", self._CLAMPED),
                ("vol_regime", "flat_run", self._CLAMPED),
            ]
        )

        assert result.significant_indicators == []
        assert sorted(result.not_validatable_tests) == [
            "atr_regime_bear_run",
            "rsi_regime_bull_run",
            "vol_regime_flat_run",
        ]
        assert result.risk_level == "LOW"

    def test_a_degenerate_test_does_not_count_towards_the_significance_denominator(self):
        """`_assess_risk_level` reported "1/2 indicators statistically
        significant" when only ONE of the two was ever measured."""
        result = self._run(
            [
                ("rsi_regime", "bull_run", self._REJECTING),
                ("vol_regime", "flat_run", self._CLAMPED),
            ]
        )

        assert result.significant_indicators == ["rsi_regime_bull_run"]
        assert any("1/1 indicators statistically significant" in factor for factor in result.risk_factors)

    def test_a_degenerate_test_does_not_raise_the_risk_level_through_its_percentile(self):
        """The clamped test's duration of 20 sits at percentile 100 over
        `_HISTORICAL` (max 6). Counting it as "very high persistence" would push
        the risk level to MEDIUM on the strength of a spell the null could not
        evaluate at all."""
        result = self._run(
            [
                ("rsi_regime", "bull_run", self._CLAMPED),
                ("atr_regime", "bear_run", self._NOT_REJECTING),
            ]
        )

        assert result.risk_level == "LOW"
        assert not any("persistence percentile" in factor for factor in result.risk_factors)


class TestPowerIsUndefinedWhenTheEffectSizeIs:
    """Judgment-day round 2, finding 4: `_estimate_persistence_power` compared
    `abs(effect_size)` against a ladder of thresholds. Every comparison against
    NaN is False, so the chain fell through to the final `else` and reported
    0.95 -- "very high power" -- for a history with no scale to standardise
    against, i.e. exactly the case where the effect size is UNDEFINED.
    """

    def test_power_is_nan_when_the_effect_size_is_nan(self):
        historical = [5] * 10  # std == 0 exactly -> effect size is NaN
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=14, historical_durations=historical)

        assert np.isnan(result.effect_size)
        assert np.isnan(result.statistical_power), (
            "an undefined effect size cannot support a power estimate; 0.95 asserted the opposite of what is known"
        )

    def test_power_is_still_a_number_when_the_effect_size_is_defined(self):
        validator = RegimeValidator(n_bootstrap=200, alpha=0.05)
        result = validator.test_current_persistence(current_duration=8, historical_durations=_HISTORICAL)

        assert np.isfinite(result.effect_size)
        assert np.isfinite(result.statistical_power)
        assert 0.0 < result.statistical_power <= 1.0
