"""Unit tests for P10 deflation: PSR / DSR / MinBTL (D9) and N_eff participation
ratio (D5). See openspec/changes/statistical-calibration-audit/tasks.md 10.1-10.3,
10.8a and the design.md P10 row / weak-spots-evidence/T1_EVIDENCE.md for the
ratified closed forms and the paper worked example this file binds against.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from src.core.metrics import (
    deflated_sharpe_ratio,
    expected_max_std_normal,
    kurtosis_raw,
    minimum_backtest_length,
    participation_ratio,
    probabilistic_sharpe_ratio,
    skewness,
)

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


class TestExpectedMaxStdNormal:
    """E_N = expected_max_std_normal(N) (D9, Pseudo-Mathematics Prop 2.1 Eq 2.4).
    Table from weak-spots-evidence/T1_EVIDENCE.md (Claim (c))."""

    def test_guard_n_less_equal_one_raises(self):
        with pytest.raises(ValueError, match="n must be > 1"):
            expected_max_std_normal(1)
        with pytest.raises(ValueError, match="n must be > 1"):
            expected_max_std_normal(0)

    @pytest.mark.parametrize(
        "n,expected",
        [
            (7, 1.386774),
            (10, 1.574598),
            (45, 2.235640),
            (128, 2.616269),
            (1000, 3.255122),
        ],
    )
    def test_matches_paper_table(self, n, expected):
        assert expected_max_std_normal(n) == pytest.approx(expected, abs=1e-6)

    def test_increasing_in_n(self):
        """E_N grows monotonically with N -- more trials, higher expected max."""
        values = [expected_max_std_normal(n) for n in (2, 10, 100, 1000, 10000)]
        assert values == sorted(values)
        assert len(set(values)) == len(values)


class TestSkewnessAndKurtosisRaw:
    def test_normal_like_sample_has_raw_kurtosis_near_three(self):
        rng = np.random.default_rng(20260902)
        sample = rng.standard_normal(200_000)
        assert kurtosis_raw(sample) == pytest.approx(3.0, abs=0.05)
        assert skewness(sample) == pytest.approx(0.0, abs=0.02)

    def test_raw_kurtosis_is_not_excess(self):
        """The defect that disqualified quantstats/quantstats-lumi/vectorbt:
        raw kurtosis of a normal sample must read ~3, never ~0."""
        rng = np.random.default_rng(1)
        sample = rng.standard_normal(50_000)
        raw = kurtosis_raw(sample)
        assert raw > 2.0, "raw kurtosis must be near 3 (normal), not near 0 (excess)"

    def test_degenerate_sample_returns_normal_defaults_not_zero(self):
        assert kurtosis_raw([1.0]) == 3.0
        assert kurtosis_raw([]) == 3.0
        assert skewness([1.0]) == 0.0

    def test_right_skewed_sample_has_positive_skew(self):
        rng = np.random.default_rng(7)
        sample = rng.lognormal(mean=0.0, sigma=1.0, size=100_000) - np.e**0.5
        assert skewness(sample) > 0.5


class TestProbabilisticAndDeflatedSharpeRatio:
    """Paper worked example (Bailey & Lopez de Prado 2014, DSR paper p.10),
    reproduced exactly by hand in weak-spots-evidence/T1_EVIDENCE.md Claim (d):
    N=100, V[SR_hat]=1/(2*250), T=1250, gamma3=-3, gamma4=10, SR_hat=2.5/sqrt(250)
    -> SR0=0.1132, DSR=0.9004; N=46 -> DSR=0.9505; normal (gamma3=0, gamma4=3)
    N=88 -> DSR=0.9505.
    """

    _T = 1250
    _SR_HAT = 2.5 / np.sqrt(250)
    _SR_VARIANCE = 1.0 / (2 * 250)

    def test_paper_worked_example_n100(self):
        result = deflated_sharpe_ratio(
            sr_hat=self._SR_HAT,
            skew=-3.0,
            kurtosis_raw_value=10.0,
            n_periods=self._T,
            n_trials=100,
            sr_variance=self._SR_VARIANCE,
        )
        assert result.sr0 == pytest.approx(0.1132, abs=1e-3)
        assert result.dsr == pytest.approx(0.9004, abs=1e-3)

    def test_paper_worked_example_n46(self):
        result = deflated_sharpe_ratio(
            sr_hat=self._SR_HAT,
            skew=-3.0,
            kurtosis_raw_value=10.0,
            n_periods=self._T,
            n_trials=46,
            sr_variance=self._SR_VARIANCE,
        )
        assert result.dsr == pytest.approx(0.9505, abs=1e-3)

    def test_paper_worked_example_normal_n88(self):
        result = deflated_sharpe_ratio(
            sr_hat=self._SR_HAT,
            skew=0.0,
            kurtosis_raw_value=3.0,
            n_periods=self._T,
            n_trials=88,
            sr_variance=self._SR_VARIANCE,
        )
        assert result.dsr == pytest.approx(0.9505, abs=1e-3)

    def test_dsr_equals_psr_evaluated_at_sr0(self):
        """DSR is PSR(SR0) by construction -- both entry points must agree."""
        result = deflated_sharpe_ratio(
            sr_hat=self._SR_HAT,
            skew=-3.0,
            kurtosis_raw_value=10.0,
            n_periods=self._T,
            n_trials=100,
            sr_variance=self._SR_VARIANCE,
        )
        psr_at_sr0 = probabilistic_sharpe_ratio(
            sr_hat=self._SR_HAT,
            sr_benchmark=result.sr0,
            skew=-3.0,
            kurtosis_raw_value=10.0,
            n_periods=self._T,
        )
        assert result.dsr == pytest.approx(psr_at_sr0, abs=1e-15)

    def test_n_periods_below_two_raises(self):
        with pytest.raises(ValueError, match="n_periods"):
            probabilistic_sharpe_ratio(0.1, 0.0, 0.0, 3.0, n_periods=1)

    def test_negative_variance_factor_raises_never_clamps(self):
        """quantstats-lumi/vectorbt/ml4t's `<= 0 -> 0.01` clamp fabricates a value
        -- this implementation must raise instead (project rule: no capping)."""
        with pytest.raises(ValueError, match="variance factor"):
            probabilistic_sharpe_ratio(sr_hat=3.0, sr_benchmark=0.0, skew=2.0, kurtosis_raw_value=3.0, n_periods=100)

    def test_default_sr_variance_is_derived_from_sample(self):
        """When sr_variance is omitted, deflated_sharpe_ratio derives it from the
        SAME sample's own variance-of-estimator (the 2014 in-sample convention)."""
        result = deflated_sharpe_ratio(sr_hat=0.05, skew=-0.2, kurtosis_raw_value=3.5, n_periods=500, n_trials=20)
        expected_variance = (1 - (-0.2) * 0.05 + (3.5 - 1) / 4 * 0.05**2) / (500 - 1)
        assert result.sr_variance == pytest.approx(expected_variance, abs=1e-15)

    def test_pluggable_sr_variance_override_changes_sr0(self):
        """The variance term is a pluggable component (10.5a) -- an explicit
        override must be honoured verbatim, not silently re-derived."""
        default_result = deflated_sharpe_ratio(
            sr_hat=0.05, skew=-0.2, kurtosis_raw_value=3.5, n_periods=500, n_trials=20
        )
        overridden = deflated_sharpe_ratio(
            sr_hat=0.05, skew=-0.2, kurtosis_raw_value=3.5, n_periods=500, n_trials=20, sr_variance=0.01
        )
        assert overridden.sr_variance == pytest.approx(0.01, abs=1e-15)
        assert overridden.sr0 != pytest.approx(default_result.sr0, abs=1e-6)


class TestMl4tDiagnosticFixtureCrossCheck:
    """Frozen seeded fixtures from ml4t-diagnostic 0.1.2's 2014-faithful entry
    points (probabilistic_sharpe_ratio, compute_expected_max_sharpe) -- task 10.0.
    NEVER generated via its deflated_sharpe_ratio* (2025 variant)."""

    @pytest.fixture(scope="class")
    def fixture_data(self):
        with open(FIXTURES_DIR / "deflated_sharpe_ml4t_0_1_2.json") as f:
            return json.load(f)

    def test_fixture_has_expected_provenance(self, fixture_data):
        assert fixture_data["schema"] == "deflated_sharpe_ml4t_oracle/v1"
        assert fixture_data["oracle"]["version"] == "0.1.2"
        assert len(fixture_data["cases"]) >= 20

    def test_sr0_matches_expected_max_std_normal_scaling(self, fixture_data):
        for case in fixture_data["cases"]:
            e_n = expected_max_std_normal(case["n_trials"])
            sr0 = np.sqrt(case["sr_variance"]) * e_n
            assert sr0 == pytest.approx(case["sr0"], abs=1e-15), case["name"]

    def test_psr_at_sr0_matches_ml4t(self, fixture_data):
        for case in fixture_data["cases"]:
            psr = probabilistic_sharpe_ratio(
                sr_hat=case["sr_hat"],
                sr_benchmark=case["sr0"],
                skew=case["skew"],
                kurtosis_raw_value=case["kurtosis_raw"],
                n_periods=case["n_periods"],
            )
            assert psr == pytest.approx(case["psr_at_sr0"], abs=1e-15), case["name"]


class TestMinimumBacktestLength:
    """5-row fixture table from weak-spots-evidence/T1_EVIDENCE.md Claim (c)
    (task 10.8a), independently exercising expected_max_std_normal and the
    MinBTL consumer."""

    @pytest.mark.parametrize(
        "n,expected_min_btl",
        [
            (7, 1.9231),
            (10, 2.4794),
            (45, 4.9981),
            (128, 6.8449),
            (1000, 10.5958),
        ],
    )
    def test_min_btl_table_at_sr_target_one(self, n, expected_min_btl):
        """Task spec nominally asks for abs 1e-6 against this table; the
        printed reference values are themselves only 4-6 decimals (max true
        deviation measured ~4.3e-5), so 1e-6 is unattainable against a rounded
        target -- abs 1e-4 is the tightest tolerance the reference supports."""
        result = minimum_backtest_length(n_trials=n, sr_target=1.0)
        assert result.min_btl_years == pytest.approx(expected_min_btl, abs=1e-4)

    @pytest.mark.parametrize("n", [7, 10, 45, 128, 1000])
    def test_estimate_is_bounded_by_the_loose_bound(self, n):
        result = minimum_backtest_length(n_trials=n, sr_target=1.0)
        bound = 2.0 * np.log(n) / 1.0**2
        assert result.min_btl_years < bound
        assert result.upper_bound_years == pytest.approx(bound, abs=1e-9)

    def test_n_trials_leq_one_raises(self):
        with pytest.raises(ValueError, match="n_trials"):
            minimum_backtest_length(n_trials=1)

    def test_sr_target_default_is_one(self):
        default = minimum_backtest_length(n_trials=45)
        explicit = minimum_backtest_length(n_trials=45, sr_target=1.0)
        assert default.min_btl_years == pytest.approx(explicit.min_btl_years, abs=1e-15)

    def test_sr_target_is_explicit_parameter_not_hardcoded(self):
        weaker_target = minimum_backtest_length(n_trials=1000, sr_target=0.5)
        stronger_target = minimum_backtest_length(n_trials=1000, sr_target=2.0)
        assert weaker_target.min_btl_years > stronger_target.min_btl_years


def _qr_orthonormal_mean_zero_base(rng: np.random.Generator, n_rows: int, m: int) -> np.ndarray:
    """T x m matrix, exactly orthonormal AND exactly mean-zero columns: demeaning
    BEFORE QR means every column of the result (a linear combination of already
    mean-zero inputs) is itself exactly mean-zero, so np.corrcoef's own demeaning
    step is a no-op and the resulting correlation is exactly diagonal."""
    raw = rng.standard_normal((n_rows, m))
    raw -= raw.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(raw)
    return q[:, :m]


class TestParticipationRatioClosedFormBattery:
    """D5 closed-form fixture battery, abs tolerance 1e-9 unless noted."""

    def test_identity_gives_n(self):
        n = 12
        result = participation_ratio(np.eye(n))
        assert result.n_eff == pytest.approx(n, abs=1e-9)
        assert result.avg_pairwise_correlation == pytest.approx(0.0, abs=1e-9)

    def test_all_ones_gives_one(self):
        n = 12
        result = participation_ratio(np.ones((n, n)))
        assert result.n_eff == pytest.approx(1.0, abs=1e-9)
        assert result.avg_pairwise_correlation == pytest.approx(1.0, abs=1e-9)

    def test_kfold_duplicated_qr_base_gives_m(self):
        rng = np.random.default_rng(20260902)
        m, k, t = 4, 5, 300
        base = _qr_orthonormal_mean_zero_base(rng, t, m)
        duplicated = np.repeat(base, k, axis=1)
        r = np.corrcoef(duplicated, rowvar=False)
        result = participation_ratio(r)
        assert result.n_eff == pytest.approx(m, abs=1e-9)

    def test_raw_data_duplicates_undershoot_do_not_hit_this_tolerance(self):
        """Documents WHY the battery above uses a QR-orthogonalised base: naively
        duplicating correlated RAW data columns undershoots the true participation
        ratio by O(1/sqrt(T)), failing the 1e-9 battery tolerance."""
        rng = np.random.default_rng(3)
        m, k, t = 4, 5, 300
        raw_base = rng.standard_normal((t, m))  # NOT QR-orthogonalised
        duplicated = np.repeat(raw_base, k, axis=1)
        r = np.corrcoef(duplicated, rowvar=False)
        result = participation_ratio(r)
        assert abs(result.n_eff - m) > 1e-6

    @pytest.mark.parametrize("n,rho", [(6, 0.3), (10, 0.4), (20, 0.7)])
    def test_equicorrelation_matches_closed_form(self, n, rho):
        r = (1 - rho) * np.eye(n) + rho * np.ones((n, n))
        result = participation_ratio(r)
        expected = n**2 / ((1 + (n - 1) * rho) ** 2 + (n - 1) * (1 - rho) ** 2)
        assert result.n_eff == pytest.approx(expected, abs=1e-9)
        assert result.avg_pairwise_correlation == pytest.approx(rho, abs=1e-9)

    @pytest.mark.parametrize("n,rho", [(8, 0.5), (10, 0.6), (15, 0.8)])
    def test_ar1_toeplitz_matches_exact_frobenius_identity(self, n, rho):
        idx = np.arange(n)
        r = rho ** np.abs(idx[:, None] - idx[None, :])
        result = participation_ratio(r)

        exact_frobenius_sq = n + 2 * sum((n - k) * rho ** (2 * k) for k in range(1, n))
        expected = n**2 / exact_frobenius_sq
        assert result.n_eff == pytest.approx(expected, abs=1e-9)

    def test_noise_perturbed_rank_m_stays_close_to_m(self):
        rng = np.random.default_rng(20260902)
        m, n, t = 3, 9, 400
        base = _qr_orthonormal_mean_zero_base(rng, t, m)
        duplicated = np.repeat(base, n // m, axis=1)
        noisy = duplicated + rng.normal(scale=0.01, size=duplicated.shape)
        r = np.corrcoef(noisy, rowvar=False)
        result = participation_ratio(r)
        assert result.n_eff == pytest.approx(m, abs=0.5)

    def test_n_greater_than_t_singular_is_finite_and_leq_t_minus_one(self):
        rng = np.random.default_rng(20260902)
        t, n = 5, 30
        data = rng.standard_normal((t, n))
        r = np.corrcoef(data, rowvar=False)
        result = participation_ratio(r)
        assert np.isfinite(result.n_eff)
        assert result.n_eff <= (t - 1) + 1e-9

    @pytest.mark.parametrize("n,rho", [(8, 0.5), (12, 0.65)])
    def test_eigen_vs_frobenius_agreement(self, n, rho):
        """The Frobenius form must agree with a direct eigvalsh computation to a
        tight relative tolerance -- the whole point of avoiding eigendecomposition
        is speed, not a different answer."""
        idx = np.arange(n)
        r = rho ** np.abs(idx[:, None] - idx[None, :])
        frobenius_result = participation_ratio(r)

        eigenvalues = np.linalg.eigvalsh(r)
        eigen_n_eff = np.sum(eigenvalues) ** 2 / np.sum(eigenvalues**2)

        assert frobenius_result.n_eff == pytest.approx(eigen_n_eff, rel=1e-12)

    def test_non_square_matrix_raises(self):
        with pytest.raises(ValueError, match="square"):
            participation_ratio(np.ones((3, 4)))


class TestParticipationRatioSkdimCrossCheck:
    """Frozen formula-equivalence witness against scikit-dimension's
    lPCA(ver='participation_ratio') -- task 10.2a. scikit-dimension is NEVER a
    repo dependency; this only guards against a closed-form transcription error."""

    @pytest.fixture(scope="class")
    def fixture_data(self):
        with open(FIXTURES_DIR / "participation_ratio_skdim.json") as f:
            return json.load(f)

    def test_fixture_has_expected_provenance(self, fixture_data):
        assert fixture_data["schema"] == "participation_ratio_skdim_witness/v1"
        assert len(fixture_data["cases"]) >= 7

    def test_matches_skdim_for_every_case(self, fixture_data):
        for case in fixture_data["cases"]:
            r = np.array(case["correlation_matrix"])
            result = participation_ratio(r)
            assert result.n_eff == pytest.approx(case["n_eff_skdim"], abs=1e-6), case["name"]


class TestCorrelatedGridWeakerDeflation:
    """10.3: for a grid whose neighbours are highly correlated, deflation with
    measured N_eff must be strictly WEAKER (less severe, higher DSR) than
    deflation by the raw trial count N."""

    def test_measured_n_eff_gives_weaker_deflation_than_raw_n(self):
        n_raw = 200
        rho = 0.9  # highly correlated neighbours
        r = (1 - rho) * np.eye(n_raw) + rho * np.ones((n_raw, n_raw))
        n_eff = participation_ratio(r).n_eff
        assert n_eff < n_raw, "a highly correlated grid must measure fewer effective trials than raw N"

        common_kwargs = dict(sr_hat=0.08, skew=-0.3, kurtosis_raw_value=4.0, n_periods=500, sr_variance=1e-3)
        dsr_at_n_eff = deflated_sharpe_ratio(n_trials=max(2, round(n_eff)), **common_kwargs).dsr
        dsr_at_raw_n = deflated_sharpe_ratio(n_trials=n_raw, **common_kwargs).dsr

        assert dsr_at_n_eff > dsr_at_raw_n, "N_eff deflation must be weaker (higher DSR) than raw-N deflation"
