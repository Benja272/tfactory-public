"""P8 calibration study: empirical size of the closed-form max-of-n sojourn test
on a simulated two-state Markov chain with a KNOWN self-transition probability
p_ii (SC2, DG13).

The null generator here is a genuine step-by-step two-state Markov chain
simulation, NOT a direct draw from the geometric distribution under test --
per the harness philosophy, ground truth for a calibration study must live
OUTSIDE the implementation it is judging (`src/simulation/calibration/`
docstrings, design.md "Ground truth outside the implementation"). The
generator is domain-specific to regime-duration testing (not a return-series
null), so it is not one of P0's registered N1-N6 generators; these studies use
P0's `clopper_pearson_interval` primitive and its `SizeStudyResult` report type
directly, and deliberately NOT the `assert_size_contains_alpha` gate, which is
registered for the exchangeable N1/N2/N6 generators only and asserts
containment of nominal alpha (see the `size_study` fixture for why neither
applies here).

See openspec/changes/statistical-calibration-audit/tasks.md 8.3.
"""

import math

import numpy as np
import pytest

from src.analysis.regime_detection import RegimeAnalysisResult
from src.analysis.statistical_validation import GatingStatistic, RegimeValidator, max_of_n_survival
from src.simulation.calibration.assertions import clopper_pearson_interval
from src.simulation.calibration.report_types import SizeStudyResult, Verdict, is_asserting_generator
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
#      spell at the end of the sample. That age is NOT length-biased, and
#      STATIONARITY PLUS THE MARKOV PROPERTY are all it takes to see why — no
#      appeal to reversibility is needed. Under stationarity the probability
#      that steps t-a+1 .. t are all state 0 is pi_0 * p_ii ** (a - 1), and the
#      probability of being in state 0 at t is pi_0, so
#      P(age >= a | in state 0 at t) = p_ii ** (a - 1) — exactly the survival
#      the closed form uses. Verified empirically below.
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

    Two filters run here, and they are NOT equally innocent:

    * Terminal state == 0. This is exactly the conditioning the production entry
      point implies ("we are in this regime right now"). It says nothing about
      how long the ongoing spell has lasted, so it leaves the age distribution
      untouched.
    * ``completed >= _GATE_MIN_HISTORICAL``. This one DOES condition on the
      ongoing run length, weakly: the horizon is fixed at 400 steps, so a longer
      ongoing spell consumes steps that could otherwise have closed another
      spell, and demanding many completed spells therefore down-weights very
      long ongoing spells. The size of that effect is what makes it ignorable
      rather than the absence of one: an expected state-0/state-1 pair costs
      1/(1 - 0.72) + 1/(1 - 0.55) = 5.8 steps, so a 400-step path closes roughly
      69 spells on average and the >= 10 floor sits deep in the lower tail —
      it is essentially never binding, and the paths it does reject are rare.
      `test_ongoing_spell_age_is_not_length_biased` measures what is left.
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


@pytest.fixture(scope="module")
def size_study(gating_replicates) -> SizeStudyResult:
    """The gating-path size study as a typed `SizeStudyResult` (SC8).

    Constructed directly rather than through `assert_size_contains_alpha`: that
    helper owns the honest-null registry for P0's exchangeable N1/N2/N6
    generators and ASSERTS containment of nominal alpha. Neither fits here. The
    generator is a domain-specific two-state Markov chain outside P0's registry,
    and the quantity the gate actually attains is the exact lattice size
    0.03744, not alpha — asserting containment of 0.05 would be asserting the
    wrong number. The honest output is `Verdict.CHARACTERIZED` with
    `asserted=False`.

    `b=0` is not a missing value: the closed-form gate draws no resamples at
    all, which is the whole point of replacing the bootstrap-of-max.
    """
    _, flags, _ = gating_replicates
    alpha = CALIBRATION_FAST.alpha
    n_sim = CALIBRATION_FAST.n_sim
    level = 0.001
    generator_id = "P8_two_state_markov_chain"

    n_reject = int(flags.sum())
    measured_size = n_reject / n_sim
    ci_lower, ci_upper = clopper_pearson_interval(n_reject, n_sim, confidence=1.0 - level)
    mc_standard_error = math.sqrt(measured_size * (1.0 - measured_size) / n_sim)

    assert not is_asserting_generator(generator_id), (
        "a generator that licensed a size ASSERTION would make Verdict.CHARACTERIZED the wrong verdict for this study"
    )

    return SizeStudyResult(
        method="geometric_sojourn_gate_single_survival",
        generator_id=generator_id,
        seed=_GATE_SEED,
        n_sim=n_sim,
        b=0,
        alpha=alpha,
        measured_size=measured_size,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        mc_standard_error=mc_standard_error,
        level=level,
        n_reject=n_reject,
        asserted=False,
        verdict=Verdict.CHARACTERIZED,
        # measured_size / alpha, NOT measured_size / exact_size: that is the
        # shared definition in `src/simulation/calibration/assertions.py:89`, and
        # a typed field that means something different in one study is not
        # comparable with the others. The exact-lattice comparison is a separate,
        # P8-local question and is asserted locally in
        # `test_gating_size_matches_the_exact_lattice_size_and_never_exceeds_alpha`
        # via Clopper-Pearson containment of `exact_size`.
        distortion_ratio=measured_size / alpha,
    )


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


def test_gating_size_matches_the_exact_lattice_size_and_never_exceeds_alpha(gating_replicates, size_study):
    """CHARACTERIZED size of the gating statistic — a SANITY BOUND, not the claim.

    The exact achieved size is p_ii ** (d_crit - 1) = 0.72 ** 10 = 0.03744, NOT
    the nominal 0.05: the geometric statistic lives on a lattice and cannot
    attain 0.05 at any integer duration.

    WHAT THIS TEST CAN AND CANNOT SHOW. At n_sim = 200 the Clopper-Pearson
    interval at level 0.001 is roughly 0.01-0.09 wide around a measured size
    near 0.04. It therefore contains BOTH 0.037 and 0.05 and CANNOT distinguish
    them: passing it is consistent with the conservative lattice size and
    equally consistent with an exactly-nominal test. This test is a coarse
    sanity bound that would catch a gross miscalibration (a size of 0.15, say),
    nothing finer.

    The 0.03744 claim is carried by
    `test_gating_verdict_equals_the_closed_form_critical_duration`, which is an
    EXACT, non-Monte-Carlo identity: the gate fires iff d >= d_crit, and the
    chain's own survival at d_crit is 0.72 ** 10 by construction. Widening this
    interval study to n_sim large enough to separate 0.037 from 0.05 would need
    on the order of 10^4 replicates and buy nothing the exact identity does not
    already give.
    """
    _, flags, _ = gating_replicates
    alpha = CALIBRATION_FAST.alpha
    n_sim = CALIBRATION_FAST.n_sim

    d_crit = _gating_critical_duration(_P_II, alpha)
    exact_size = _P_II ** (d_crit - 1)
    assert exact_size == pytest.approx(0.0374390624, abs=1e-9)
    assert exact_size < alpha, "the lattice size must be conservative relative to nominal alpha"

    assert size_study.verdict is Verdict.CHARACTERIZED
    assert size_study.asserted is False, (
        "the P8 chain generator is not one of P0's exchangeable-by-construction N1/N2/N6 "
        "generators, so only a characterized distortion is licensed (honest-null rule, SC8)"
    )
    assert size_study.n_sim == n_sim
    assert size_study.measured_size == pytest.approx(size_study.n_reject / n_sim)

    # `distortion_ratio` is the SHARED calibration contract measured_size /
    # alpha (`src/simulation/calibration/assertions.py:89`), which is what makes
    # this study's field commensurable with every other size study in the suite.
    # The P8-specific comparison against the exact LATTICE size is a different
    # quantity and stays local -- it is the Clopper-Pearson containment assertion
    # below. Storing the lattice ratio in the typed field would silently redefine
    # the field for one study and make cross-study comparison meaningless.
    assert size_study.distortion_ratio == pytest.approx(size_study.measured_size / alpha), (
        "distortion_ratio must be measured_size / alpha, the definition every other "
        "SizeStudyResult in the suite carries"
    )

    assert size_study.ci_lower <= exact_size <= size_study.ci_upper, (
        f"P8 GATING (single_survival) size={size_study.measured_size:.4f} "
        f"(n_reject={size_study.n_reject}/{n_sim}) Clopper-Pearson[level={size_study.level}]="
        f"({size_study.ci_lower:.4f}, {size_study.ci_upper:.4f}) excludes the exact "
        f"lattice size {exact_size:.4f} -- known p_ii={_P_II}, d_crit={d_crit}"
    )
    assert size_study.ci_lower <= alpha, (
        f"P8 GATING size={size_study.measured_size:.4f} over-rejects: Clopper-Pearson lower bound "
        f"{size_study.ci_lower:.4f} lies above nominal alpha={alpha}"
    )
    # The bound really is too coarse to separate the two candidate sizes: state
    # that explicitly rather than letting a reader infer precision it lacks.
    assert size_study.ci_lower <= exact_size and size_study.ci_upper >= alpha, (
        "this interval was expected to contain BOTH the exact lattice size and nominal alpha; "
        "if it no longer does, the sanity-bound framing in this docstring is stale"
    )
    assert int(flags.sum()) == size_study.n_reject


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
