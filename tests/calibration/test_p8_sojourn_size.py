"""P8 calibration study: empirical size of the closed-form max-of-n sojourn test
on a simulated two-state Markov chain with a KNOWN self-transition probability
p_ii (SC2, DG13).

The null generator here is a genuine step-by-step two-state Markov chain
simulation, NOT a direct draw from the geometric distribution under test --
per the harness philosophy, ground truth for a calibration study must live
OUTSIDE the implementation it is judging (`src/simulation/calibration/`
docstrings, design.md "Ground truth outside the implementation"). The
generator is domain-specific to regime-duration testing (not a return-series
null), so it is not one of P0's registered N1-N6 generators; this study uses
P0's `clopper_pearson_interval` primitive directly instead of the N1/N2/N6-only
`assert_size_contains_alpha` gate (which only owns report_types.py's
honest-null registry, out of P8's exclusive-ownership manifest).

See openspec/changes/statistical-calibration-audit/tasks.md 8.3.
"""

import numpy as np
import pytest

from src.analysis.statistical_validation import max_of_n_survival
from src.simulation.calibration.assertions import clopper_pearson_interval
from src.simulation.calibration.tiers import CALIBRATION_FAST

pytestmark = pytest.mark.calibration_fast

_SEED = 20260819
_P_II = 0.72  # known self-transition probability for state 0
_P_JJ = 0.55  # known self-transition probability for state 1
_N_SPELLS = 20


def _simulate_state0_durations(rng: np.random.Generator, p_ii: float, p_jj: float, n_durations: int) -> np.ndarray:
    """Step-by-step two-state Markov chain simulation.

    Returns EXACTLY ``n_durations`` completed state-0 sojourn durations via
    run-length encoding of the simulated path -- independent ground truth for
    the closed-form geometric survival, built without ever drawing directly
    from a geometric distribution.
    """
    durations = []
    state = 0
    run = 0
    expected_steps_per_pair = 1.0 / (1.0 - p_ii) + 1.0 / (1.0 - p_jj)
    batch_size = max(2000, int(10 * n_durations * expected_steps_per_pair))

    while len(durations) < n_durations:
        draws = rng.random(batch_size)
        for u in draws:
            stay_prob = p_ii if state == 0 else p_jj
            if state == 0:
                run += 1
            if u >= stay_prob:
                if state == 0:
                    durations.append(run)
                    run = 0
                state = 1 - state
            if len(durations) >= n_durations:
                break

    return np.array(durations[:n_durations], dtype=int)


def test_max_of_n_sojourn_test_size_on_simulated_geometric_chain():
    """The max-of-n test rejects at (or below) alpha, contained in the
    Clopper-Pearson interval, when the observed 'current' spell is genuinely
    the maximum of n spells drawn from the KNOWN chain -- checked against
    independently chain-simulated ground truth, not against the formula's own
    output (SC2)."""
    alpha = CALIBRATION_FAST.alpha
    n_sim = CALIBRATION_FAST.n_sim
    level = 0.001

    rng = np.random.default_rng(_SEED)
    n_reject = 0
    for _ in range(n_sim):
        durations = _simulate_state0_durations(rng, _P_II, _P_JJ, _N_SPELLS)
        current = int(np.max(durations))
        p_value = max_of_n_survival(current, _P_II, _N_SPELLS)
        if p_value <= alpha:
            n_reject += 1

    measured_size = n_reject / n_sim
    ci_lower, ci_upper = clopper_pearson_interval(n_reject, n_sim, confidence=1.0 - level)

    assert ci_lower <= alpha <= ci_upper, (
        f"P8 max-of-n sojourn test size={measured_size:.4f} (n_reject={n_reject}/{n_sim}) "
        f"Clopper-Pearson[level={level}]=({ci_lower:.4f}, {ci_upper:.4f}) excludes alpha={alpha} "
        f"-- known p_ii={_P_II}, n_spells={_N_SPELLS}"
    )


def test_max_of_n_survival_matches_chain_simulated_tail_probability():
    """Direct ground-truth check (independent of the size study above): the
    closed-form P(max of n >= d) must match the empirical tail frequency of
    the chain-simulated max, within Monte Carlo error."""
    rng = np.random.default_rng(_SEED + 1)
    n_reps = 2000
    maxima = np.empty(n_reps)
    for i in range(n_reps):
        durations = _simulate_state0_durations(rng, _P_II, _P_JJ, _N_SPELLS)
        maxima[i] = np.max(durations)

    d = int(np.median(maxima))  # pick a duration near the bulk of the distribution
    empirical_tail = float(np.mean(maxima >= d))
    closed_form_tail = max_of_n_survival(d, _P_II, _N_SPELLS)
    mc_se = float(np.sqrt(empirical_tail * (1.0 - empirical_tail) / n_reps))

    assert abs(empirical_tail - closed_form_tail) <= 4.0 * mc_se, (
        f"empirical P(max>={d})={empirical_tail:.4f} vs closed-form={closed_form_tail:.4f}, "
        f"exceeds 4x Monte Carlo SE={mc_se:.4f}"
    )
