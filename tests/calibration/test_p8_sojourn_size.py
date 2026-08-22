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

import math

import numpy as np
import pytest

from src.analysis.regime_detection import RegimeAnalysisResult
from src.analysis.statistical_validation import GatingStatistic, RegimeValidator, max_of_n_survival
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


# --- Pre-merge finding 1: size study on the GATING statistic ------------------
#
# The study above calibrates `max_of_n_survival`, but production gates on
# `single_survival`: `PersistenceTestResult.p_value` / `.is_significant` and the
# Benjamini-Hochberg input in `validate_multiple_indicators` all read the
# single-regime number. A calibration study that measures a statistic the code
# never gates on proves nothing about the gate, so the study below drives the
# REAL production entry point (`RegimeValidator.test_current_regime_persistence`)
# end to end and measures how often it declares significance under a chain whose
# p_ii is KNOWN.
#
# CHARACTERIZED VERDICT (not a nominal-alpha claim). The gate is valid but
# STRICTLY CONSERVATIVE, and the mechanism is the DISCRETENESS of the geometric
# support -- not the inspection paradox. Two facts drive it:
#
#   1. The "current" spell handed to the gate is the AGE of the ongoing state-0
#      spell at the end of the sample. For a stationary two-state chain that age
#      is NOT length-biased: the chain is memoryless and (being two-state and
#      stationary) reversible, so P(age >= a | in state 0) = p_ii ** (a - 1),
#      exactly the survival the closed form uses. Verified empirically below.
#   2. The statistic p_ii ** (d - 1) is supported on a lattice, so the test can
#      only reject at integer durations. At p_ii=0.72, alpha=0.05 it rejects iff
#      d >= 11, and P(D >= 11) = 0.72 ** 10 = 0.03744 -- the EXACT achieved size,
#      strictly below the nominal 0.05. There is no continuity correction that
#      recovers 0.05 without over-rejecting at d = 10.
#
# The tests therefore assert the MEASURED behaviour (empirical size consistent
# with the exact lattice size, and no evidence of over-rejection above nominal),
# not uniformity that a discrete statistic cannot deliver.

_GATE_SEED = 20260822
_GATE_PATH_STEPS = 400  # fixed horizon: the stopping rule must NOT depend on the ongoing run length
_GATE_MIN_HISTORICAL = 10  # RegimeValidator.test_current_persistence hard-requires >= 10


def _gating_critical_duration(p_ii: float, alpha: float) -> int:
    """Smallest integer d whose single-regime survival falls strictly below alpha.

    Derived from logs independently of `geometric_survival`: p_ii ** (d - 1) < alpha
    <=> (d - 1) > log(alpha) / log(p_ii), so d = floor(ratio) + 2 in both the
    integer and non-integer cases.
    """
    return math.floor(math.log(alpha) / math.log(p_ii)) + 2


def _simulate_path_ending_in_state0(rng: np.random.Generator, p_ii: float, p_jj: float) -> np.ndarray:
    """Step-by-step two-state chain over a FIXED horizon, started from the
    stationary distribution and accepted only when it ends in state 0 (so an
    ongoing state-0 spell exists) with enough completed state-0 spells behind it.

    Rejection sampling on the terminal state is exactly the conditioning the
    production entry point implies ("we are in this regime right now"); it does
    not touch the ongoing run length, so the age distribution is unbiased.
    """
    stationary_p0 = (1.0 - p_jj) / ((1.0 - p_ii) + (1.0 - p_jj))
    while True:
        states = np.empty(_GATE_PATH_STEPS, dtype=int)
        state = 0 if rng.random() < stationary_p0 else 1
        for t in range(_GATE_PATH_STEPS):
            states[t] = state
            if rng.random() >= (p_ii if state == 0 else p_jj):
                state = 1 - state
        if states[-1] != 0:
            continue
        # Count completed state-0 spells: transitions 0 -> 1 inside the path.
        completed = int(np.sum((states[:-1] == 0) & (states[1:] == 1)))
        if completed >= _GATE_MIN_HISTORICAL:
            return states


def _regime_result_from_path(states: np.ndarray) -> "RegimeAnalysisResult":
    class _KnownChainModel:
        transmat_ = np.array([[_P_II, 1.0 - _P_II], [1.0 - _P_JJ, _P_JJ]])

    return RegimeAnalysisResult(
        asset_symbol="SIM",
        timeframe="1d",
        analysis_period=("2020-01-01", "2020-12-31"),
        fitted_model=_KnownChainModel(),
        hidden_states=states,
        state_labels={0: "state_0", 1: "state_1"},
        current_state=0,
        current_state_label="state_0",
        model_selection_results={},
        selected_n_states=2,
        feature_names=["f"],
        features_scaled=True,
    )


@pytest.fixture(scope="module")
def gating_replicates():
    """Run the production gate over n_sim independent chains with a KNOWN p_ii.

    Returns (current_durations, significance_flags, gating_labels): the exact
    numbers `PersistenceTestResult` exposed, one per replicate.
    """
    rng = np.random.default_rng(_GATE_SEED)
    validator = RegimeValidator(n_bootstrap=200, alpha=CALIBRATION_FAST.alpha)

    durations = []
    flags = []
    labels = []
    for _ in range(CALIBRATION_FAST.n_sim):
        states = _simulate_path_ending_in_state0(rng, _P_II, _P_JJ)
        result = validator.test_current_regime_persistence(
            _regime_result_from_path(states), ohlc_data=None, test_state=0
        )
        durations.append(result.sojourn_null.current_duration)
        flags.append(bool(result.is_significant))
        labels.append(result.sojourn_null.gating_statistic)

    return np.array(durations), np.array(flags), labels


def test_gating_statistic_under_study_is_the_one_production_gates_on(gating_replicates):
    """Bind the study to the gate: if production ever switches the verdict to
    the selection-adjusted number, this study stops describing the gate and
    must fail rather than silently calibrate the wrong statistic."""
    _, _, labels = gating_replicates

    assert len(labels) == CALIBRATION_FAST.n_sim
    assert set(labels) == {GatingStatistic.SINGLE_SURVIVAL}


def test_gating_verdict_equals_the_closed_form_critical_duration(gating_replicates):
    """Exact (non-Monte-Carlo) equivalence: the production gate fires on exactly
    the lattice points the closed form says it should."""
    durations, flags, _ = gating_replicates
    d_crit = _gating_critical_duration(_P_II, CALIBRATION_FAST.alpha)

    assert d_crit == 11, f"expected the p_ii=0.72/alpha=0.05 rejection threshold at d=11, got {d_crit}"
    np.testing.assert_array_equal(flags, durations >= d_crit)
    # Both branches must actually be exercised -- otherwise the equality above
    # would be satisfied by a degenerate all-False comparison.
    assert flags.sum() >= 1, "no replicate rejected: the study never exercised the significant branch"
    assert (~flags).sum() >= 1, "every replicate rejected: the study never exercised the non-significant branch"


def test_gating_size_matches_the_exact_lattice_size_and_never_exceeds_alpha(gating_replicates):
    """CHARACTERIZED size of the gating statistic.

    The exact achieved size is p_ii ** (d_crit - 1) = 0.72 ** 10 = 0.03744, NOT
    the nominal 0.05: the geometric statistic lives on a lattice and cannot
    attain 0.05 at any integer duration. The empirical size must be consistent
    with that exact value, and must show no evidence of over-rejection above
    nominal alpha.
    """
    _, flags, _ = gating_replicates
    alpha = CALIBRATION_FAST.alpha
    n_sim = CALIBRATION_FAST.n_sim
    level = 0.001

    d_crit = _gating_critical_duration(_P_II, alpha)
    exact_size = _P_II ** (d_crit - 1)
    assert exact_size == pytest.approx(0.0374390624, abs=1e-9)
    assert exact_size < alpha, "the lattice size must be conservative relative to nominal alpha"

    n_reject = int(flags.sum())
    measured_size = n_reject / n_sim
    ci_lower, ci_upper = clopper_pearson_interval(n_reject, n_sim, confidence=1.0 - level)

    assert ci_lower <= exact_size <= ci_upper, (
        f"P8 GATING (single_survival) size={measured_size:.4f} (n_reject={n_reject}/{n_sim}) "
        f"Clopper-Pearson[level={level}]=({ci_lower:.4f}, {ci_upper:.4f}) excludes the exact "
        f"lattice size {exact_size:.4f} -- known p_ii={_P_II}, d_crit={d_crit}"
    )
    assert ci_lower <= alpha, (
        f"P8 GATING size={measured_size:.4f} over-rejects: Clopper-Pearson lower bound "
        f"{ci_lower:.4f} lies above nominal alpha={alpha}"
    )


def test_ongoing_spell_age_is_not_length_biased(gating_replicates):
    """Names the mechanism explicitly: the conservativeness comes from lattice
    discreteness, NOT from an inspection-paradox bias in the ongoing spell. If
    the age were length-biased the empirical survival would sit ABOVE the
    closed form at every duration; it does not.
    """
    durations, _, _ = gating_replicates
    n_sim = CALIBRATION_FAST.n_sim

    for d in (2, 4, 6):
        empirical = float(np.mean(durations >= d))
        closed_form = _P_II ** (d - 1)
        mc_se = math.sqrt(closed_form * (1.0 - closed_form) / n_sim)
        assert abs(empirical - closed_form) <= 4.0 * mc_se, (
            f"ongoing-spell age survival at d={d}: empirical={empirical:.4f} vs "
            f"closed-form={closed_form:.4f}, exceeds 4x MC SE={mc_se:.4f} -- the age is "
            "not distributed as the memoryless geometric the null assumes"
        )
