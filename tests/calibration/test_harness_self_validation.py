"""Harness self-validation: assertion primitives verified against closed-form
ground truth BEFORE they are trusted to judge production code.

Every assertion here compares against an analytically known value (binomial
coverage, a directly-controlled true rejection rate, the discrete uniform
support, or a synthetic estimator with known convergence behavior) — never
against a recorded output of the code under test (SC11, implementation
condition 3).
"""

import numpy as np
import pytest

from src.simulation.calibration.assertions import (
    CalibrationAssertionError,
    anderson_darling_uniformity,
    assert_size_contains_alpha,
    assert_stable_n_vs_4n,
    clopper_pearson_interval,
)
from src.simulation.calibration.baselines import (
    BaselineArtifact,
    GateMeasurement,
    UnmeasuredGateNote,
    compare_baselines,
    load_baseline,
    save_baseline,
)
from src.simulation.calibration.granularity import measure_granularity
from src.simulation.calibration.null_generators import N1IIDGaussian, N6EquicorrelatedPanel
from src.simulation.calibration.tiers import CalibrationTier, TierConfig, get_tier_config

pytestmark = pytest.mark.calibration_fast


class TestClopperPearsonCoverage:
    """0.1: Clopper-Pearson coverage against a simulated binomial with known coverage."""

    @staticmethod
    def _empirical_coverage(true_p: float, n_trials: int, confidence: float, n_replicates: int, seed: int) -> float:
        rng = np.random.default_rng(seed)
        draws = rng.binomial(n_trials, true_p, size=n_replicates)
        covered = 0
        for n_success in draws:
            lower, upper = clopper_pearson_interval(int(n_success), n_trials, confidence=confidence)
            if lower <= true_p <= upper:
                covered += 1
        return covered / n_replicates

    def test_coverage_matches_nominal_confidence(self):
        coverage = self._empirical_coverage(true_p=0.05, n_trials=100, confidence=0.95, n_replicates=3000, seed=1)
        # Clopper-Pearson is conservative by construction: empirical coverage must
        # be at least the nominal confidence, within the Monte Carlo error of a
        # 3000-replicate study (closed-form guarantee, Clopper & Pearson 1934).
        assert coverage >= 0.95 - 0.02, f"measured coverage {coverage:.4f} below nominal 0.95"

    def test_coverage_matches_nominal_confidence_different_p_and_n(self):
        # Triangulation: a different true_p, n_trials and confidence level still
        # holds — proves the interval formula, not a hardcoded pair of numbers.
        coverage = self._empirical_coverage(true_p=0.30, n_trials=40, confidence=0.99, n_replicates=3000, seed=2)
        assert coverage >= 0.99 - 0.01, f"measured coverage {coverage:.4f} below nominal 0.99"


class TestN1AndN6Generators:
    """0.2: N1 reproducibility, and N6 recovers rho within MC error via a shared
    row-index vector."""

    def test_n1_same_seed_gives_identical_draw(self):
        generator = N1IIDGaussian(sigma=0.01)
        sample_a = generator.generate(n_obs=200, n_series=3, seed=7)
        sample_b = generator.generate(n_obs=200, n_series=3, seed=7)
        np.testing.assert_array_equal(sample_a.values, sample_b.values)

    def test_n1_different_seed_gives_different_draw(self):
        # Triangulation: proves the seed is actually consumed, not hardcoded.
        generator = N1IIDGaussian(sigma=0.01)
        sample_a = generator.generate(n_obs=200, n_series=3, seed=7)
        sample_b = generator.generate(n_obs=200, n_series=3, seed=8)
        assert not np.array_equal(sample_a.values, sample_b.values)

    def test_n6_recovers_target_correlation_with_shared_row_index(self):
        generator = N6EquicorrelatedPanel(rho=0.9, sigma=0.01)
        sample = generator.generate(n_obs=5000, n_series=10, seed=11)

        corr_matrix = np.corrcoef(sample.values, rowvar=False)
        off_diagonal = corr_matrix[~np.eye(10, dtype=bool)]
        measured_rho = float(np.mean(off_diagonal))

        assert abs(measured_rho - 0.9) < 0.02, f"measured rho={measured_rho:.4f}, expected ~0.9"
        assert sample.shared_row_index is not None
        assert len(sample.shared_row_index) == 5000

    def test_n6_at_rho_zero_shows_no_correlation(self):
        # Triangulation: a different rho recovers a genuinely different measured
        # correlation — proves the generator responds to its rho parameter.
        generator = N6EquicorrelatedPanel(rho=0.0, sigma=0.01)
        sample = generator.generate(n_obs=5000, n_series=10, seed=12)
        corr_matrix = np.corrcoef(sample.values, rowvar=False)
        off_diagonal = corr_matrix[~np.eye(10, dtype=bool)]
        measured_rho = float(np.mean(off_diagonal))
        assert abs(measured_rho) < 0.05, f"measured rho={measured_rho:.4f}, expected ~0.0"

    def test_n6_shared_row_index_is_applied_identically_across_all_columns(self):
        # Distributional checks alone cannot tell a genuinely SHARED permutation
        # from independent per-column permutations — iid draws are exchangeable,
        # so both would recover the same measured correlation. This asserts the
        # shared-index property structurally: the exact rng-consumption order
        # documented in N6EquicorrelatedPanel.generate (common, idio, then one
        # shared permutation) is reproduced independently and checked against
        # both sample.shared_row_index and every column of sample.values.
        seed = 13
        n_obs, n_series, rho, sigma = 400, 6, 0.4, 0.02
        generator = N6EquicorrelatedPanel(rho=rho, sigma=sigma)
        sample = generator.generate(n_obs=n_obs, n_series=n_series, seed=seed)

        rng = np.random.default_rng(seed)
        base_common = rng.normal(0.0, 1.0, size=n_obs)
        base_idio = rng.normal(0.0, 1.0, size=(n_obs, n_series))
        expected_shared_row_index = rng.permutation(n_obs)

        np.testing.assert_array_equal(sample.shared_row_index, expected_shared_row_index)

        common = base_common[expected_shared_row_index]
        idio = base_idio[expected_shared_row_index, :]
        factor_loading = np.sqrt(rho)
        idio_loading = np.sqrt(1.0 - rho)

        for col in range(n_series):
            expected_column = sigma * (factor_loading * common + idio_loading * idio[:, col])
            np.testing.assert_allclose(
                sample.values[:, col],
                expected_column,
                atol=1e-12,
                err_msg=f"column {col} was not reindexed by the SAME shared_row_index as the common factor",
            )


class TestInflatedSizeAssertionFails:
    """0.3: a test with true level 2*alpha fails, message reports the measured
    number (SC2 "Inflated test fails with a measured number")."""

    def test_inflated_level_fails_with_measured_number_in_message(self):
        alpha = 0.05
        n_sim = 200
        rng = np.random.default_rng(21)
        n_reject = int(np.sum(rng.random(n_sim) < 2 * alpha))

        with pytest.raises(CalibrationAssertionError) as exc_info:
            assert_size_contains_alpha(
                n_reject=n_reject,
                n_sim=n_sim,
                alpha=alpha,
                generator_id="N1",
                method="synthetic_2x_inflation",
                seed=21,
                b=99,
            )

        message = str(exc_info.value)
        assert f"n_sim={n_sim}" in message
        assert "measured size=" in message
        assert "interval=" in message

    def test_correctly_sized_test_passes(self):
        # Triangulation (SC2 "Correctly sized test passes"): true level == alpha
        # does NOT raise — proves the assertion is not vacuously always-failing.
        alpha = 0.05
        n_sim = 200
        rng = np.random.default_rng(22)
        n_reject = int(np.sum(rng.random(n_sim) < alpha))

        result = assert_size_contains_alpha(
            n_reject=n_reject,
            n_sim=n_sim,
            alpha=alpha,
            generator_id="N1",
            method="synthetic_correctly_sized",
            seed=22,
            b=99,
        )
        assert result.verdict.value == "pass"


class TestDiscreteUniformityNotFlaggedForDiscretizationAlone:
    """0.4: p-values from the discrete uniform on {1/100, ..., 1} at B=99 must
    not fail on discretization alone."""

    def test_discrete_uniform_pvalues_do_not_fail_on_discretization_alone(self):
        m = 99
        rng = np.random.default_rng(31)
        p_values = rng.integers(1, m + 2, size=300) / (m + 1)

        result = anderson_darling_uniformity(p_values, m=m, seed=31)
        assert result.p_value > 0.05, f"discrete-uniform draw incorrectly flagged: p={result.p_value:.4f}"
        assert result.verdict.value == "pass"

    def test_concentrated_pvalues_are_correctly_flagged_non_uniform(self):
        # Triangulation: proves the test isn't vacuously always-passing — real
        # non-uniformity (p-values concentrated near 0) IS caught.
        m = 99
        rng = np.random.default_rng(32)
        p_values = rng.integers(1, 11, size=300) / (m + 1)

        result = anderson_darling_uniformity(p_values, m=m, seed=32)
        assert result.p_value < 0.05, f"concentrated p-values NOT flagged: p={result.p_value:.4f}"
        assert result.verdict.value == "fail"


class TestNVs4NStabilityCheck:
    """0.5: an estimator defined as max over simulated paths is flagged
    n-dependent by the n-vs-4n check."""

    @staticmethod
    def _max_of_gaussians(n_sim: int, seed: int) -> float:
        rng = np.random.default_rng(seed)
        return float(np.max(rng.normal(0.0, 1.0, size=n_sim)))

    @staticmethod
    def _mean_of_gaussians(n_sim: int, seed: int) -> float:
        rng = np.random.default_rng(seed)
        return float(np.mean(rng.normal(0.0, 1.0, size=n_sim)))

    def test_max_estimator_is_flagged_n_dependent(self):
        with pytest.raises(CalibrationAssertionError, match="n-dependent"):
            assert_stable_n_vs_4n(self._max_of_gaussians, n=50, seed=41, n_repeats=40)

    def test_mean_estimator_is_stable(self):
        # Triangulation: a genuinely convergent estimator PASSES — proves the
        # check does not always fail regardless of input.
        result = assert_stable_n_vs_4n(self._mean_of_gaussians, n=200, seed=42)
        assert result.stable is True


class TestTierConfig:
    """Tiers reject B=1000 and any B that does not attain an exact level; the two
    registered tiers (fast, deep) construct successfully with their documented
    attained level of exactly alpha."""

    def test_b_1000_is_rejected(self):
        with pytest.raises(ValueError, match="rejected"):
            TierConfig(
                tier=CalibrationTier.FAST,
                b=1000,
                n_sim=200,
                max_wall_clock_seconds=60.0,
                detects_inflation_factor=2.0,
            )

    def test_non_exact_level_b_is_rejected(self):
        # Triangulation: a different B that also fails alpha*(B+1) integer check.
        with pytest.raises(ValueError, match="exact level"):
            TierConfig(
                tier=CalibrationTier.FAST,
                b=100,
                n_sim=200,
                max_wall_clock_seconds=60.0,
                detects_inflation_factor=2.0,
            )

    def test_fast_tier_attains_exact_alpha(self):
        fast = get_tier_config(CalibrationTier.FAST)
        assert fast.b == 99
        assert fast.attained_level == pytest.approx(0.05)

    def test_deep_tier_attains_exact_alpha(self):
        deep = get_tier_config(CalibrationTier.DEEP)
        assert deep.b == 999
        assert deep.attained_level == pytest.approx(0.05)


class TestGranularityMeasurement:
    """Granularity counts distinct criterion values and flags when B replicates
    cannot resolve the requested alpha."""

    def test_distinct_values_are_counted_correctly(self):
        # 5 distinct values, repeated to fill b=20 replicates.
        criterion_values = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 4)
        result = measure_granularity(criterion_values, window_bars=60, b=20, alpha=0.05, generator_id="N1", seed=1)
        assert result.distinct_count == 5

    def test_insufficient_granularity_fails_to_resolve_alpha(self):
        # Triangulation: 5 distinct values cannot resolve alpha=0.05 (needs >= 20).
        criterion_values = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 4)
        result = measure_granularity(criterion_values, window_bars=60, b=20, alpha=0.05, generator_id="N1", seed=1)
        assert result.resolves_alpha is False

    def test_sufficient_granularity_resolves_alpha(self):
        # Triangulation: 99 distinct values DOES resolve alpha=0.05 (needs >= 20).
        criterion_values = np.linspace(0.0, 1.0, 99)
        result = measure_granularity(criterion_values, window_bars=150, b=99, alpha=0.05, generator_id="N1", seed=1)
        assert result.resolves_alpha is True


class TestBaselineArtifact:
    """BaselineArtifact round-trips through JSON without losing information, and
    compare_baselines computes the correct per-gate delta."""

    @staticmethod
    def _make_artifact(
        engine_contract_id: str, measured_level: float, gate_name: str = "layer_2_permutation"
    ) -> BaselineArtifact:
        return BaselineArtifact(
            engine_contract_id=engine_contract_id,
            git_sha="abc1234",
            created_at="2026-08-18T00:00:00Z",
            gates=(
                GateMeasurement(
                    gate_name=gate_name,
                    verdict="PASS",
                    p_value=0.04,
                    measured_level=measured_level,
                    n_reject=8,
                    n_sim=200,
                    seed=1,
                    tier="calibration_deep",
                    ci_lower=0.02,
                    ci_upper=0.09,
                    alpha=0.05,
                    b=99,
                    n_attempted=200,
                    n_not_validatable=0,
                ),
            ),
        )

    def test_save_and_load_round_trip(self, tmp_path):
        artifact = self._make_artifact("pre_contract", measured_level=0.09)
        path = tmp_path / "B0.json"

        save_baseline(artifact, path)
        loaded = load_baseline(path)

        assert loaded.engine_contract_id == "pre_contract"
        assert loaded.gates[0].measured_level == pytest.approx(0.09)
        assert loaded.gates[0].gate_name == "layer_2_permutation"

    def test_invalid_engine_contract_id_is_rejected(self):
        # Triangulation: an unregistered contract id raises, proving the field
        # is validated rather than accepted verbatim.
        with pytest.raises(ValueError, match="engine_contract_id"):
            self._make_artifact("some_other_contract", measured_level=0.09)

    def test_compare_baselines_computes_measured_level_delta(self):
        before = self._make_artifact("pre_contract", measured_level=0.09)
        after = self._make_artifact("contract_a_v1", measured_level=0.05)

        delta = compare_baselines(before, after)

        assert len(delta.gate_deltas) == 1
        assert delta.gate_deltas[0].gate_name == "layer_2_permutation"
        assert delta.gate_deltas[0].delta == pytest.approx(0.05 - 0.09)

    def test_compare_baselines_reports_gates_present_in_only_one_baseline(self):
        # A gate present in only one baseline must not be silently dropped from
        # the delta — it belongs in only_in_before/only_in_after instead.
        before = self._make_artifact("pre_contract", measured_level=0.09, gate_name="layer_2_permutation")
        after = self._make_artifact("contract_a_v1", measured_level=0.05, gate_name="layer_4_wf_permutation")

        delta = compare_baselines(before, after)

        assert delta.gate_deltas == ()
        assert delta.only_in_before == ("layer_2_permutation",)
        assert delta.only_in_after == ("layer_4_wf_permutation",)

    def test_unmeasured_gates_are_recorded_explicitly_and_round_trip(self, tmp_path):
        # A gate that was NOT measured must still be an explicit, typed record —
        # never a silent omission (Benjamin's B0-scope decision, 2026-08-18).
        artifact = BaselineArtifact(
            engine_contract_id="pre_contract",
            git_sha="abc1234",
            created_at="2026-08-18T00:00:00Z",
            gates=(),
            unmeasured_gates=(
                UnmeasuredGateNote(
                    gate_name="layer_1_optimization",
                    reason="no formal PASS/FAIL gate exists on OptimizationResult today",
                ),
            ),
        )
        assert artifact.unmeasured_gates[0].gate_name == "layer_1_optimization"

        path = tmp_path / "B0_unmeasured.json"
        save_baseline(artifact, path)
        reloaded = load_baseline(path)

        assert len(reloaded.unmeasured_gates) == 1
        assert reloaded.unmeasured_gates[0].reason == "no formal PASS/FAIL gate exists on OptimizationResult today"
