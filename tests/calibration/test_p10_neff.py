"""P10 calibration report: N_eff (participation ratio, D5) estimate stability
under finite-sample noise, and a DSR (D9) sensitivity study.

Unlike tests/unit/test_deflated_sharpe.py -- which binds exact closed forms at
tight tolerances against known matrices/parameters -- this module measures how
the ESTIMATOR behaves under realistic finite-sample conditions: N_eff computed
from a SAMPLE correlation matrix (not the population matrix itself) across many
seeded draws, and DSR's response to varying track-record length. Both PSR/DSR/
N_eff are REPORTING ONLY (never a gate), so this module characterizes rather
than asserts a size/power guarantee -- no Clopper-Pearson interval is needed.

See openspec/changes/statistical-calibration-audit/tasks.md 10.4.
"""

import numpy as np
import pytest

from src.core.metrics import deflated_sharpe_ratio, participation_ratio
from src.simulation.calibration.tiers import CALIBRATION_FAST

pytestmark = pytest.mark.calibration_fast

_SEED = 20260902
_N_SIM = CALIBRATION_FAST.n_sim
_N_SERIES = 30
_RHO = 0.5
_T_BARS = 250

_THEORETICAL_N_EFF = _N_SERIES**2 / ((1 + (_N_SERIES - 1) * _RHO) ** 2 + (_N_SERIES - 1) * (1 - _RHO) ** 2)


def _sample_measured_n_eff(seed: int) -> float:
    """One finite-sample draw: T_BARS observations of an N_SERIES-variate
    equicorrelated normal, measured via the SAMPLE correlation matrix (not the
    population matrix `participation_ratio` is exact on in the unit-test battery)."""
    rng = np.random.default_rng(seed)
    cov = (1 - _RHO) * np.eye(_N_SERIES) + _RHO * np.ones((_N_SERIES, _N_SERIES))
    cholesky_factor = np.linalg.cholesky(cov)
    z = rng.standard_normal((_T_BARS, _N_SERIES))
    data = z @ cholesky_factor.T
    sample_corr = np.corrcoef(data, rowvar=False)
    return participation_ratio(sample_corr).n_eff


@pytest.fixture(scope="module")
def measured_n_eff_replicates() -> np.ndarray:
    root = np.random.SeedSequence(_SEED)
    seeds = [int(child.generate_state(1)[0]) for child in root.spawn(_N_SIM)]
    return np.array([_sample_measured_n_eff(s) for s in seeds])


def test_n_eff_estimate_is_unbiased_around_the_population_value(measured_n_eff_replicates):
    """Averaged over many finite-sample draws, the measured N_eff must cluster
    around the theoretical (population) participation ratio -- no systematic
    bias from the Frobenius-form estimator itself at a realistic T/N ratio."""
    measured_mean = float(np.mean(measured_n_eff_replicates))
    relative_error = abs(measured_mean - _THEORETICAL_N_EFF) / _THEORETICAL_N_EFF
    assert relative_error < 0.05, (
        f"measured mean N_eff={measured_mean:.3f} vs theoretical={_THEORETICAL_N_EFF:.3f} "
        f"(relative error {relative_error:.3%}) -- exceeds the 5% stability budget"
    )


def test_n_eff_estimate_dispersion_is_bounded(measured_n_eff_replicates):
    """The coefficient of variation across seeds must stay bounded -- a
    diagnostic that is wildly unstable run-to-run would be misleading, not
    merely imprecise."""
    mean = float(np.mean(measured_n_eff_replicates))
    std = float(np.std(measured_n_eff_replicates, ddof=1))
    coefficient_of_variation = std / mean
    assert coefficient_of_variation < 0.15, (
        f"N_eff coefficient of variation={coefficient_of_variation:.3%} across {_N_SIM} seeded "
        f"draws (T={_T_BARS}, N={_N_SERIES}, rho={_RHO}) -- exceeds the 15% stability budget"
    )


def test_n_eff_never_exceeds_t_minus_one_across_replicates(measured_n_eff_replicates):
    """The D5 invariant (N_eff <= T-1) must hold on every single finite-sample
    draw, not just in expectation."""
    assert np.all(measured_n_eff_replicates <= (_T_BARS - 1) + 1e-6)


class TestDeflatedSharpeSensitivityStudy:
    """DSR fixture study (D9): holding the paper worked example's moments fixed,
    DSR must respond monotonically and continuously to track-record length and
    trial count -- no discontinuities that would make the WARNING misleading."""

    _SR_HAT = 2.5 / np.sqrt(250)
    _SKEW = -3.0
    _KURTOSIS_RAW = 10.0
    _SR_VARIANCE = 1.0 / (2 * 250)

    def test_dsr_increases_with_track_record_length(self):
        """More observations (T) at the SAME Sharpe ratio and moments must
        raise confidence (DSR), holding N_trials/SR_variance fixed -- the
        PSR denominator shrinks with T, sharpening the z-score."""
        track_record_lengths = (250, 500, 1000, 1250, 2500, 5000)
        dsr_values = [
            deflated_sharpe_ratio(
                sr_hat=self._SR_HAT,
                skew=self._SKEW,
                kurtosis_raw_value=self._KURTOSIS_RAW,
                n_periods=t,
                n_trials=100,
                sr_variance=self._SR_VARIANCE,
            ).dsr
            for t in track_record_lengths
        ]
        assert dsr_values == sorted(dsr_values), f"DSR must be non-decreasing in T, got {dsr_values}"

    def test_dsr_decreases_with_trial_count(self):
        """More trials searched (N) at fixed sample evidence must raise SR0 (a
        harder bar to clear) and therefore LOWER DSR -- more multiple-testing
        pressure, less confidence the observed SR reflects real skill."""
        trial_counts = (10, 46, 88, 100, 500)
        dsr_values = [
            deflated_sharpe_ratio(
                sr_hat=self._SR_HAT,
                skew=self._SKEW,
                kurtosis_raw_value=self._KURTOSIS_RAW,
                n_periods=1250,
                n_trials=n,
                sr_variance=self._SR_VARIANCE,
            ).dsr
            for n in trial_counts
        ]
        assert dsr_values == sorted(dsr_values, reverse=True), f"DSR must be non-increasing in N, got {dsr_values}"

    def test_paper_worked_example_reproduced_as_a_report_row(self):
        """The same D9 closed-form point this module's sensitivity study
        perturbs around, recorded here as the study's anchor row."""
        result = deflated_sharpe_ratio(
            sr_hat=self._SR_HAT,
            skew=self._SKEW,
            kurtosis_raw_value=self._KURTOSIS_RAW,
            n_periods=1250,
            n_trials=100,
            sr_variance=self._SR_VARIANCE,
        )
        assert result.sr0 == pytest.approx(0.1132, abs=1e-3)
        assert result.dsr == pytest.approx(0.9004, abs=1e-3)
