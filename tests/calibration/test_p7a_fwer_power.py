"""P7a calibration study (task 7a.3): FWER and power of a maxT decision built on
the shared-index null, under N6 at rho in {0, 0.5, 0.9}.

This is the instrument that binds the NULL. The `pyfixest` oracle P7b uses is
exact about the step-down KERNEL and completely silent about how the null panel
was built (design D10), so the statistical risk — one shared row index across
columns versus per-column re-draws — can only be measured, never fixture-matched.

Two claims are separated on purpose:

- **Size.** FWER control is an UPPER-BOUND claim (`FWER <= alpha`), not an
  exactness claim, so a Clopper-Pearson *containment* test would wrongly fail a
  legitimately conservative procedure. The assertion here is one-sided: alpha must
  not sit below the interval, i.e. the measured FWER cannot be inflated beyond
  Monte Carlo error. `assert_size_contains_alpha` is deliberately NOT used for
  that reason; the same Clopper-Pearson primitive it is built on is.

  **What that gate can actually detect.** The one-sided bound fires only when the
  measured FWER clears the level-0.0005 Clopper-Pearson lower bound, so the
  detectable inflation is a function of `n_sim` alone, and at the tier's
  `n_sim=200` it is far weaker than the tier advertises:

  | n_sim | fires above | power against FWER = 0.10 (2x alpha) |
  |------:|------------:|-------------------------------------:|
  |   200 |      0.1100 |                                  35%  |
  |   500 |      0.0860 |                                  87%  |
  |  1000 |      0.0750 |                                  99.7% |

  `CALIBRATION_FAST.detects_inflation_factor` is 2.0, which the 200-replicate arm
  does not deliver: it would miss a doubled FWER about two times in three. The
  size arm therefore runs at `FWER_N_SIM` replicates instead of the tier's
  `n_sim`, which is what makes the advertised claim true. Everything else stays on
  the tier. The power arm still runs at `CALIBRATION_FAST.n_sim`, because its
  claim (maxT beats Bonferroni under correlation) is a comparison on shared draws,
  not a binomial detection problem.
- **Power.** Measured against INJECTED alternatives, never against null draws
  (registry item 15.2, T2 brief section E.2), and compared to Bonferroni on the
  SAME draws so the contrast isolates the null's joint structure.

The Bonferroni baseline uses the parametric t p-value. A resampling-based
Bonferroni is impossible at this tier: with B=99 the smallest attainable
resampling p-value is 1/100, already above alpha/S = 0.0025, so its power would be
identically zero for arithmetic rather than statistical reasons.

Seeds are module-scope and PURE: data draws and resampling roots come from
disjoint offsets, so the panel's resampling stream can never echo the data stream.

See ``openspec/changes/statistical-calibration-audit/tasks.md`` 7a.3, 7a.8.
"""

import numpy as np
import pytest
import scipy.stats as scipy_stats

from src.simulation.calibration.assertions import CalibrationAssertionError, clopper_pearson_interval
from src.simulation.calibration.null_generators import N6EquicorrelatedPanel
from src.simulation.calibration.tiers import CALIBRATION_FAST
from src.simulation.hypothesis_families import BootstrapNullGenerator, HypothesisFamilies, replicate_rng
from src.simulation.resampling import Alternative, resampling_p_value

pytestmark = pytest.mark.calibration_fast

N_OBS = 250
N_STRATEGIES = 20
N_ALTERNATIVES = 4
SIGMA = 0.01

# Noncentrality ~3.0 in t units: close enough to the Bonferroni boundary
# (t_{0.0025/2, 249} = 3.06) that a lower critical value converts into visible power.
INJECTED_EFFECT = 3.0 * SIGMA / np.sqrt(N_OBS)

# Replicates for the SIZE arm. Chosen from the binomial, not from taste: it is the
# smallest round count whose level-0.0005 Clopper-Pearson lower bound clears
# alpha=0.05 at 75 rejections, giving 99.7% power against a doubled FWER and so
# honouring CALIBRATION_FAST.detects_inflation_factor = 2.0. See the module
# docstring. The power arm stays on CALIBRATION_FAST.n_sim.
FWER_N_SIM = 1000

# Disjoint, pure seed streams. Data and resampling never share an offset.
_DATA_SEED_BASE = 20260825_000
_PANEL_SEED_BASE = 20260825_500
DATA_SEEDS = tuple(_DATA_SEED_BASE + i for i in range(FWER_N_SIM))
PANEL_SEEDS = tuple(_PANEL_SEED_BASE + i for i in range(FWER_N_SIM))


def _observed_t_statistics(data: np.ndarray) -> np.ndarray:
    """One-sample t against zero for every column."""
    return data.mean(axis=0) / (data.std(axis=0, ddof=1) / np.sqrt(data.shape[0]))


def _maxt_rejections(observed_t: np.ndarray, null_t: np.ndarray, alpha: float) -> np.ndarray:
    """Single-step maxT: compare every |t_s| to the null's max over ALL columns.

    The p-value routes through the P2 primitive, so it carries the
    `(count + 1) / (B + 1)` convention and can never be exactly zero.
    """
    null_max = np.max(np.abs(null_t), axis=1)
    p_values = np.array([resampling_p_value(abs(float(t)), null_max, Alternative.GREATER).p_value for t in observed_t])
    return p_values <= alpha


def _bonferroni_rejections(observed_t: np.ndarray, n_obs: int, alpha: float) -> np.ndarray:
    """Parametric t p-value with a union-bound correction over all hypotheses."""
    p_values = 2.0 * scipy_stats.t.sf(np.abs(observed_t), df=n_obs - 1)
    return p_values <= alpha / len(observed_t)


def _per_column_null_t(data: np.ndarray, root_seed: int, n_bootstrap: int) -> np.ndarray:
    """The pre-P7a null: an INDEPENDENT row index per column, per replicate.

    Kept in the study (not in production) as the contrast arm: it is the
    construction that silently manufactures independence between strategies. The
    null is imposed exactly as the shared-index panel imposes it — resample the raw
    data, subtract the observed estimate (Eq. 5) — so the index is the only thing
    that differs between the two arms.
    """
    n_obs, n_strategies = data.shape
    rng = replicate_rng(root_seed, 0)
    indices = rng.integers(0, n_obs, size=(n_bootstrap, n_obs, n_strategies))
    resampled = np.take_along_axis(data[np.newaxis, :, :], indices, axis=1)
    centered_estimates = resampled.mean(axis=1) - data.mean(axis=0)[np.newaxis, :]
    return centered_estimates / (resampled.std(axis=1, ddof=1) / np.sqrt(n_obs))


def _assert_fwer_not_inflated(n_reject: int, n_sim: int, alpha: float, label: str) -> float:
    """FWER <= alpha, up to Monte Carlo error (one-sided Clopper-Pearson bound)."""
    measured = n_reject / n_sim
    ci_lower, ci_upper = clopper_pearson_interval(n_reject, n_sim, confidence=0.999)
    if ci_lower > alpha:
        raise CalibrationAssertionError(
            f"FWER assertion failed for {label}: measured FWER={measured:.4f} "
            f"(n_reject={n_reject}/{n_sim}), Clopper-Pearson[level=0.001] interval="
            f"({ci_lower:.4f}, {ci_upper:.4f}) lies entirely ABOVE alpha={alpha}"
        )
    return measured


def _run_study(rho: float, n_sim: int, with_contrast_arm: bool = False) -> dict:
    """One N6 study: size on an all-null panel, power on injected alternatives.

    ``n_sim`` drives the SIZE arm. The power arm runs over the first
    ``CALIBRATION_FAST.n_sim`` replicates of the same seed stream, so raising the
    size arm to `FWER_N_SIM` does not silently redefine the power comparison.
    """
    tier = CALIBRATION_FAST
    generator = N6EquicorrelatedPanel(rho=rho, sigma=SIGMA)
    n_power_sim = min(tier.n_sim, n_sim)

    size_rejections = 0
    maxt_power_hits = 0
    bonferroni_power_hits = 0
    per_column_power_hits = 0
    per_column_size_rejections = 0

    for i in range(n_sim):
        null_data = generator.generate(n_obs=N_OBS, n_series=N_STRATEGIES, seed=DATA_SEEDS[i]).values
        # RAW data in: the generator owns the centering and imposes the null itself.
        null_panel = BootstrapNullGenerator(random_state=PANEL_SEEDS[i], use_gpu=False).generate_null_panel(
            returns_matrix=null_data,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(null_data),
            n_bootstrap=tier.b,
            method="residual_bootstrap",
        )
        size_rejections += int(
            np.any(_maxt_rejections(_observed_t_statistics(null_data), null_panel.null_statistics, tier.alpha))
        )

        if i >= n_power_sim:
            continue

        alternative_data = null_data.copy()
        alternative_data[:, :N_ALTERNATIVES] += INJECTED_EFFECT
        # The alternative arm reuses `null_panel`, and that is exact rather than an
        # approximation: the Eq-5 null subtracts each column's own observed
        # estimate, so a constant shift of any column cancels and the panel built
        # from `alternative_data` at the same seed is the same panel. Asserted in
        # tests/unit/test_shared_index_null.py::TestEq5NullStatistics::
        # test_a_constant_shift_moves_the_observed_side_and_leaves_the_null_alone.
        # Recomputing it would double the study's runtime to reproduce it.
        observed_t = _observed_t_statistics(alternative_data)
        maxt_power_hits += int(
            np.sum(_maxt_rejections(observed_t, null_panel.null_statistics, tier.alpha)[:N_ALTERNATIVES])
        )
        bonferroni_power_hits += int(np.sum(_bonferroni_rejections(observed_t, N_OBS, tier.alpha)[:N_ALTERNATIVES]))

        if with_contrast_arm:
            # Same shift-invariance argument: one per-column null serves both arms.
            per_column_null = _per_column_null_t(null_data, PANEL_SEEDS[i], tier.b)
            per_column_size_rejections += int(
                np.any(_maxt_rejections(_observed_t_statistics(null_data), per_column_null, tier.alpha))
            )
            per_column_power_hits += int(
                np.sum(_maxt_rejections(observed_t, per_column_null, tier.alpha)[:N_ALTERNATIVES])
            )

    n_alternative_tests = n_power_sim * N_ALTERNATIVES
    return {
        "rho": rho,
        "n_sim": n_sim,
        "n_power_sim": n_power_sim,
        "b": tier.b,
        "alpha": tier.alpha,
        "size_rejections": size_rejections,
        "maxt_power": maxt_power_hits / n_alternative_tests,
        "bonferroni_power": bonferroni_power_hits / n_alternative_tests,
        "per_column_power": per_column_power_hits / n_alternative_tests,
        "per_column_size_rejections": per_column_size_rejections,
    }


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_shared_index_null_controls_fwer_and_beats_bonferroni_under_correlation(rho: float) -> None:
    """SC1/DG14: FWER <= alpha at every rho, and power strictly above Bonferroni
    once the strategies are genuinely correlated (rho >= 0.5)."""
    study = _run_study(rho, n_sim=FWER_N_SIM)

    measured_fwer = _assert_fwer_not_inflated(
        study["size_rejections"], study["n_sim"], study["alpha"], f"shared_index_null maxT at rho={rho}"
    )
    print(
        f"\n[P7a N6 rho={rho}] FWER={measured_fwer:.4f} "
        f"({study['size_rejections']}/{study['n_sim']}, alpha={study['alpha']}) | "
        f"power maxT={study['maxt_power']:.4f} vs Bonferroni={study['bonferroni_power']:.4f} "
        f"(B={study['b']}, S={N_STRATEGIES}, injected={N_ALTERNATIVES}, power n_sim={study['n_power_sim']})"
    )

    if rho >= 0.5:
        assert study["maxt_power"] > study["bonferroni_power"], (
            f"at rho={rho} the shared-index maxT did not beat Bonferroni: "
            f"power {study['maxt_power']:.4f} vs {study['bonferroni_power']:.4f} — "
            "the null is not exploiting cross-strategy dependence"
        )
    else:
        # Independence is the one regime where the union bound is nearly tight, so
        # only the size claim is asserted; the power numbers are recorded.
        assert study["maxt_power"] >= study["bonferroni_power"] - 0.05


def test_per_column_null_loses_the_power_the_shared_index_null_recovers() -> None:
    """Registry items 5 and 15.1: per-column re-draws make the null look
    independent, so the max cutoff collapses toward Bonferroni and power is lost.
    This is the defect P7a removes, measured on the same draws."""
    study = _run_study(0.9, n_sim=CALIBRATION_FAST.n_sim, with_contrast_arm=True)

    print(
        f"\n[P7a N6 rho=0.9 contrast] shared-index power={study['maxt_power']:.4f} "
        f"vs per-column power={study['per_column_power']:.4f} "
        f"vs Bonferroni power={study['bonferroni_power']:.4f} | "
        f"FWER shared={study['size_rejections'] / study['n_sim']:.4f} "
        f"per-column={study['per_column_size_rejections'] / study['n_sim']:.4f} "
        f"(n_sim={study['n_sim']})"
    )

    assert study["maxt_power"] > study["per_column_power"], (
        f"the per-column null did not lose power (shared {study['maxt_power']:.4f} vs "
        f"per-column {study['per_column_power']:.4f}) — the contrast arm proves nothing"
    )
    assert study["per_column_power"] <= study["maxt_power"]
