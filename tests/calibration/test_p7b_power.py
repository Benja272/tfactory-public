"""P7b calibration study (tasks 7b.4, 7b.4a, 7b.10a): what the kernel oracle cannot bind.

The `pyfixest` fixtures in ``tests/unit/test_romano_wolf_fidelity.py`` bind the
step-down ARITHMETIC exactly and say nothing at all about statistical risk. This
file is the other half of design D10: it measures the two quantities the oracle is
silent about, and it measures them the way the project measures every other one.

**Size is an upper-bound claim, and the assertion is one-sided.** FWER control
means ``FWER <= alpha``, not ``FWER == alpha``, so a containment test would fail a
legitimately conservative procedure for being conservative. The gate fires only
when the measured rate clears a one-sided Clopper-Pearson lower bound, which is
the same convention P7a's study uses (see ``tests/calibration/test_p7a_fwer_power.py``
for why ``assert_size_contains_alpha`` is deliberately not used here).

**Power is measured against INJECTED alternatives of known effect size, never
against null draws.** That distinction is the whole of D8: the number the library
used to report as ``power_estimate`` was the rejection rate of its own NULL
distribution, which is a size wearing power's name. Power is not a property of a
procedure applied to a null, so it cannot be computed inside the library at all —
it needs an alternative, and only a study that CONSTRUCTS one has it. The
comparison is against Bonferroni on the SAME draws, so the contrast isolates what
the shared-index null buys and not the luck of a dataset — and against a
Bonferroni ORIENTED the way the procedure under test is oriented, because a
two-sided union bound compared against a one-sided procedure measures the factor
of two before it measures anything else.

**Replicate counts are chosen from the binomial, not from taste.** The size arm
runs at ``FWER_N_SIM`` rather than the tier's ``n_sim`` for exactly the reason
P7a's study documents: at ``n_sim = 200`` the one-sided bound only fires above a
measured FWER of 0.11, which would miss a doubled error rate about two times in
three, and the tier advertises ``detects_inflation_factor = 2.0``. The power arm
stays on the tier, because a comparison on shared draws is not a binomial
detection problem.

Seeds are module-scope and PURE: data draws, resampling roots and the Reality
Check's own root come from disjoint offsets, so no stream can echo another.

See ``openspec/changes/statistical-calibration-audit/tasks.md`` 7b.4, 7b.4a, 7b.10a.
"""

import numpy as np
import pytest
import scipy.stats as scipy_stats

from src.simulation.calibration.assertions import CalibrationAssertionError, clopper_pearson_interval
from src.simulation.calibration.null_generators import N6EquicorrelatedPanel
from src.simulation.calibration.tiers import CALIBRATION_FAST
from src.simulation.hypothesis_families import BootstrapNullGenerator, HypothesisFamilies
from src.simulation.reality_check import reality_check_p_value
from src.simulation.romano_wolf import RomanoWolfProcedure, romano_wolf_stepdown

pytestmark = pytest.mark.calibration_fast

RHO = 0.9
N_OBS = 250
N_STRATEGIES = 20
N_ALTERNATIVES = 4
SIGMA = 0.01

# Noncentrality ~3.0 in t units: close enough to the Bonferroni boundary
# (t_{0.0025/2, 249} = 3.06) that a lower critical value converts into visible
# power, and far enough from it that the comparison is not decided by rounding.
INJECTED_EFFECT = 3.0 * SIGMA / np.sqrt(N_OBS)

# The smallest round replicate count whose level-0.0005 Clopper-Pearson lower bound
# clears alpha = 0.05 at 75 rejections: 99.7% power against a doubled FWER, which
# is what makes CALIBRATION_FAST.detects_inflation_factor = 2.0 true rather than
# advertised. Same derivation as P7a's study; see its module docstring for the table.
FWER_N_SIM = 1000

# Disjoint, pure seed streams. Data, panel and Reality Check never share an offset.
DATA_SEEDS = tuple(20260830_000 + i for i in range(FWER_N_SIM))
PANEL_SEEDS = tuple(20260831_000 + i for i in range(FWER_N_SIM))
RC_SEEDS = tuple(20260832_000 + i for i in range(FWER_N_SIM))

# The Reality Check arms are their own study with their own shape: ONE p-value per
# dataset rather than S, so a size arm counts datasets directly and needs no
# family-wise reduction. Same replicate count as the step-down size arm, and for
# the same binomial reason — at 400 the one-sided bound only fires above a measured
# 0.091, which would miss a doubled size most of the time.
RC_N_SIM = FWER_N_SIM
RC_N_OBS = 200
RC_N_MODELS = 10
RC_N_BOOTSTRAP = 199
RC_INJECTED_EFFECT = 3.2 * SIGMA / np.sqrt(RC_N_OBS)

# The Reality Check arms run at MODERATE correlation, not at the step-down gate's
# rho = 0.9, and the choice is forced by what each arm has to demonstrate. The
# winner's curse is a function of how many EFFECTIVELY INDEPENDENT models the
# argmax gets to choose between: at rho = 0.9 all ten columns move together, the
# maximum is barely more extreme than any single column, and the naive test that
# ignores selection over-rejects at 0.050 against the Reality Check's 0.040 — a
# four-dataset gap that demonstrates nothing. At rho = 0.3 the same naive test
# rejects at 0.1375 against 0.055, nearly three times the nominal level, which is
# the winner's curse actually visible. Power still beats the union bound there
# (0.7550 vs 0.7260 one-sided), so nothing is traded away for the clearer
# contrast. Every number in this paragraph is from the exploratory sweep across
# rho in {0.0, 0.2, 0.3, 0.5, 0.9} at n_sim = 400 with a TWO-SIDED naive arm, run
# before the choice was fixed; the arms below run at n_sim = RC_N_SIM with the
# naive arm oriented one-sided, so their printed rates are not these and are not
# meant to reconcile with them.
RC_RHO = 0.3


def _observed_t_statistics(data: np.ndarray) -> np.ndarray:
    """One-sample t against zero for every column."""
    return data.mean(axis=0) / (data.std(axis=0, ddof=1) / np.sqrt(data.shape[0]))


def _bonferroni_rejections(observed_t: np.ndarray, n_obs: int, alpha: float) -> np.ndarray:
    """TWO-SIDED parametric t p-value with a union-bound correction over all hypotheses.

    Parametric on purpose. A resampling-based Bonferroni is arithmetically
    impossible at this tier: with B = 99 the smallest attainable resampling
    p-value is 1/100, already above alpha/S = 0.0025, so its power would be
    identically zero for reasons that have nothing to do with the procedure.

    Two-sided is the right orientation for the step-down arms, which run
    ``alternative='two-sided'``. It is the WRONG orientation for a one-sided
    procedure — see ``_one_sided_bonferroni_rejections`` and the sidedness note in
    ``TestRealityCheckSizeAndPower``.
    """
    p_values = 2.0 * scipy_stats.t.sf(np.abs(observed_t), df=n_obs - 1)
    return p_values <= alpha / len(observed_t)


def _one_sided_bonferroni_rejections(observed_t: np.ndarray, n_obs: int, alpha: float) -> np.ndarray:
    """The same union bound, oriented GREATER: no ``abs``, no factor of two.

    A comparator has to test the same hypothesis as the procedure it is compared
    against, or the contrast measures the orientation rather than the method. The
    Reality Check asks "is the best of S models ABOVE the benchmark", so its
    Bonferroni counterpart is the one-sided union bound. Against the two-sided one
    the critical value sits at t = 2.845 instead of 2.601 (df = 199), and the
    difference alone is worth several points of power.
    """
    p_values = scipy_stats.t.sf(observed_t, df=n_obs - 1)
    return p_values <= alpha / len(observed_t)


def _assert_fwer_not_inflated(n_reject: int, n_sim: int, alpha: float, label: str) -> float:
    """FWER <= alpha, up to Monte Carlo error (one-sided Clopper-Pearson bound).

    ``confidence=0.999`` splits its 0.001 between the two tails, so the LOWER bound
    this gate fires on sits at level 0.0005 — the number the replicate-count
    derivation at the top of the module is written against.
    """
    measured = n_reject / n_sim
    ci_lower, ci_upper = clopper_pearson_interval(n_reject, n_sim, confidence=0.999)
    if ci_lower > alpha:
        raise CalibrationAssertionError(
            f"FWER assertion failed for {label}: measured FWER={measured:.4f} "
            f"(n_reject={n_reject}/{n_sim}), Clopper-Pearson lower bound at level 0.0005 "
            f"(two-sided confidence 0.999, interval ({ci_lower:.4f}, {ci_upper:.4f})) lies entirely "
            f"ABOVE alpha={alpha}"
        )
    return measured


def _romano_wolf_rejections(panel, alpha: float) -> np.ndarray:
    """The studentized step-down's per-hypothesis decisions, as a boolean mask.

    Calls the KERNEL rather than ``RomanoWolfProcedure.stepdown_from_panel``, and
    the reason is worth stating rather than hiding: the procedure refuses fewer
    than 500 replicates as an operational stability policy, while
    ``CALIBRATION_FAST`` fixes B = 99. The two are not in conflict — B = 99 makes
    alpha = 0.05 attainable (the p-value floor is 1/100) so the procedure is
    well-defined there, and the kernel computes exactly what the procedure
    computes; the 500-replicate minimum is about how much the critical values
    wobble between runs, not about whether the arithmetic is right.

    Reaching around a guard is only acceptable if the guarded path is measured
    too, so ``test_the_production_entry_point_agrees_at_its_own_minimum`` runs the
    real ``stepdown_from_panel`` above the minimum and checks that its DECISIONS
    equal the kernel's on every replicate. That equality is what carries the
    claim: it is exact and per-replicate, so it holds whatever the FWER arm's
    replicate count would have been able to detect.
    """
    decision = romano_wolf_stepdown(
        test_statistics=panel.observed_statistics,
        null_statistics=panel.studentized_null_statistics,
        alternative="two-sided",
        alpha=alpha,
    )
    return decision.rejected


def _run_stepdown_study(n_sim: int) -> dict:
    """N6 at rho = 0.9: size on an all-null panel, power on injected alternatives.

    ``n_sim`` drives the SIZE arm; the power arm runs over the first
    ``CALIBRATION_FAST.n_sim`` replicates of the same seed stream, so raising the
    size arm does not silently redefine the power comparison.
    """
    tier = CALIBRATION_FAST
    generator = N6EquicorrelatedPanel(rho=RHO, sigma=SIGMA)
    n_power_sim = min(tier.n_sim, n_sim)

    size_rejections = 0
    stepdown_power_hits = 0
    bonferroni_power_hits = 0
    stepdown_size_hits = 0

    for i in range(n_sim):
        null_data = generator.generate(n_obs=N_OBS, n_series=N_STRATEGIES, seed=DATA_SEEDS[i]).values
        # RAW data in: the generator owns the centering and imposes the null itself.
        panel = BootstrapNullGenerator(random_state=PANEL_SEEDS[i], use_gpu=False).generate_null_panel(
            returns_matrix=null_data,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(null_data),
            n_bootstrap=tier.b,
            method="residual_bootstrap",
        )

        null_decisions = _romano_wolf_rejections(panel, tier.alpha)
        size_rejections += int(np.any(null_decisions))
        stepdown_size_hits += int(np.sum(null_decisions))

        if i >= n_power_sim:
            continue

        alternative_data = null_data.copy()
        alternative_data[:, :N_ALTERNATIVES] += INJECTED_EFFECT
        # Reusing `panel` for the alternative arm is exact, not an approximation:
        # Eq. 5 subtracts each column's OWN observed estimate, so a constant shift
        # of any column cancels out of the null entirely and the panel built from
        # `alternative_data` at the same seed is the same panel. Asserted in
        # tests/unit/test_shared_index_null.py::TestEq5NullStatistics. Only the
        # observed side moves, so it is recomputed here and the null is not.
        shifted_panel = BootstrapNullGenerator(random_state=PANEL_SEEDS[i], use_gpu=False).generate_null_panel(
            returns_matrix=alternative_data,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(alternative_data),
            n_bootstrap=tier.b,
            method="residual_bootstrap",
        )
        stepdown_power_hits += int(np.sum(_romano_wolf_rejections(shifted_panel, tier.alpha)[:N_ALTERNATIVES]))
        bonferroni_power_hits += int(
            np.sum(_bonferroni_rejections(_observed_t_statistics(alternative_data), N_OBS, tier.alpha)[:N_ALTERNATIVES])
        )

    n_alternative_tests = n_power_sim * N_ALTERNATIVES
    return {
        "n_sim": n_sim,
        "n_power_sim": n_power_sim,
        "b": tier.b,
        "alpha": tier.alpha,
        "size_rejections": size_rejections,
        "stepdown_false_positives": stepdown_size_hits,
        "stepdown_power": stepdown_power_hits / n_alternative_tests,
        "bonferroni_power": bonferroni_power_hits / n_alternative_tests,
    }


class TestStudentizedStepDownUnderN6:
    """7b.4a: the gate that binds the statistical risk, at rho = 0.9."""

    def test_fwer_is_controlled_and_power_beats_bonferroni(self) -> None:
        study = _run_stepdown_study(n_sim=FWER_N_SIM)

        measured_fwer = _assert_fwer_not_inflated(
            study["size_rejections"], study["n_sim"], study["alpha"], f"rw_studentized step-down at rho={RHO}"
        )
        print(
            f"\n[P7b N6 rho={RHO}] FWER={measured_fwer:.4f} "
            f"({study['size_rejections']}/{study['n_sim']}, alpha={study['alpha']}) | "
            f"power step-down={study['stepdown_power']:.4f} vs Bonferroni={study['bonferroni_power']:.4f} "
            f"(B={study['b']}, S={N_STRATEGIES}, injected={N_ALTERNATIVES}, power n_sim={study['n_power_sim']}) | "
            f"per-hypothesis false positives under the null={study['stepdown_false_positives']}"
        )

        assert study["stepdown_power"] > study["bonferroni_power"], (
            f"at rho={RHO} the studentized step-down did not beat Bonferroni: "
            f"power {study['stepdown_power']:.4f} vs {study['bonferroni_power']:.4f} — the step-down is not "
            "exploiting cross-strategy dependence, which is the only reason to prefer it to the union bound"
        )

    def test_the_production_entry_point_agrees_at_its_own_minimum(self) -> None:
        """The guarded path, measured: `stepdown_from_panel` above 500 replicates.

        Two things on the same draws, and only the first is a claim.

        The CLAIM is that the production entry point returns exactly what the
        kernel the other arms use returns — asserted per replicate, at exact
        equality, so those arms measure the shipped procedure and not a lookalike.

        The FWER number below is CORROBORATION, not a second gate. At n_sim = 200
        the one-sided bound only fires above a measured 0.11, so it would miss a
        doubled error rate about two times in three; a pass here says the size at
        B = 999 is not grossly wrong, and the size arm at FWER_N_SIM is what
        actually binds it.
        """
        tier = CALIBRATION_FAST
        generator = N6EquicorrelatedPanel(rho=RHO, sigma=SIGMA)
        n_bootstrap = 999
        n_sim = tier.n_sim

        size_rejections = 0
        for i in range(n_sim):
            null_data = generator.generate(n_obs=N_OBS, n_series=N_STRATEGIES, seed=DATA_SEEDS[i]).values
            panel = BootstrapNullGenerator(random_state=PANEL_SEEDS[i], use_gpu=False).generate_null_panel(
                returns_matrix=null_data,
                hypothesis_family=HypothesisFamilies.returns_vs_zero(null_data),
                n_bootstrap=n_bootstrap,
                method="residual_bootstrap",
            )
            result = RomanoWolfProcedure(alpha=tier.alpha).stepdown_from_panel(panel, alternative="two-sided")
            kernel = _romano_wolf_rejections(panel, tier.alpha)

            from_procedure = np.zeros(result.num_hypotheses, dtype=bool)
            from_procedure[result.rejected_hypotheses] = True
            assert np.array_equal(from_procedure, kernel), (
                f"replicate {i}: stepdown_from_panel and the kernel disagree, so the other arms of this "
                "study do not measure the shipped procedure"
            )
            size_rejections += int(np.any(from_procedure))

        measured = _assert_fwer_not_inflated(
            size_rejections, n_sim, tier.alpha, f"stepdown_from_panel at B={n_bootstrap}, rho={RHO}"
        )
        print(
            f"\n[P7b production entry point] FWER={measured:.4f} ({size_rejections}/{n_sim}, "
            f"alpha={tier.alpha}, B={n_bootstrap}) — above the procedure's own 500-replicate minimum"
        )

    def test_power_is_measured_against_alternatives_and_exceeds_size(self) -> None:
        """7b.4: power and size are different quantities, and power is the larger one.

        The check that would have caught the defect D8 removes: if "power" were
        computed from null draws it would BE the size, and this comparison would
        come out equal instead of strictly ordered.
        """
        study = _run_stepdown_study(n_sim=CALIBRATION_FAST.n_sim)
        per_hypothesis_size = study["stepdown_false_positives"] / (study["n_sim"] * N_STRATEGIES)

        print(
            f"\n[P7b power vs size] power={study['stepdown_power']:.4f} against an injected effect of "
            f"{INJECTED_EFFECT:.6f} ({3.0} t-units) vs per-hypothesis size={per_hypothesis_size:.4f} "
            f"(n_sim={study['n_sim']})"
        )

        assert study["stepdown_power"] > per_hypothesis_size, (
            f"measured power {study['stepdown_power']:.4f} does not exceed the measured size "
            f"{per_hypothesis_size:.4f} — a 'power' that equals the size is the size"
        )
        assert per_hypothesis_size <= study["alpha"]


def _run_reality_check_study(effect: float, n_sim: int) -> dict:
    """One Reality Check arm: ONE p-value per dataset, over ``n_sim`` datasets.

    Under ``effect = 0`` every model is null, so the p-value should be roughly
    uniform and the rejection rate a size. Under an injected best, the rejection
    rate is a power. The naive per-column arm is recorded alongside: it is the test
    that ignores having selected, and its rejection rate under the null is the
    winner's curse, measured.
    """
    alpha = CALIBRATION_FAST.alpha

    rejections = 0
    bonferroni_rejections = 0
    one_sided_bonferroni_rejections = 0
    naive_winner_rejections = 0
    rc_only = 0
    oriented_bonferroni_only = 0
    p_values = np.empty(n_sim)

    for i in range(n_sim):
        rng = np.random.default_rng(DATA_SEEDS[i])
        common = rng.normal(size=(RC_N_OBS, 1))
        idiosyncratic = rng.normal(size=(RC_N_OBS, RC_N_MODELS))
        differentials = SIGMA * (np.sqrt(RC_RHO) * common + np.sqrt(1.0 - RC_RHO) * idiosyncratic)
        differentials[:, 0] += effect

        result = reality_check_p_value(
            differentials,
            n_bootstrap=RC_N_BOOTSTRAP,
            studentized=True,
            method="residual_bootstrap",
            random_state=RC_SEEDS[i],
        )
        p_values[i] = result.p_value
        rejections += int(result.p_value <= alpha)

        observed_t = _observed_t_statistics(differentials)
        bonferroni_rejections += int(np.any(_bonferroni_rejections(observed_t, RC_N_OBS, alpha)))
        oriented = bool(np.any(_one_sided_bonferroni_rejections(observed_t, RC_N_OBS, alpha)))
        one_sided_bonferroni_rejections += int(oriented)

        # The two comparators are run on the SAME dataset, so the margin between
        # their rates is a paired quantity: how often each one rejects where the
        # other does not is what says whether the margin is a real difference or a
        # handful of coin flips.
        rc_only += int(bool(result.p_value <= alpha) and not oriented)
        oriented_bonferroni_only += int(oriented and not bool(result.p_value <= alpha))

        # The naive test: take the winner, test it as if it had been named in
        # advance. No selection correction at all. Oriented GREATER, like the
        # Reality Check and the oriented Bonferroni arm — the two-sided version of
        # this comparator was the same unlabelled sidedness mismatch that was
        # removed from the Bonferroni arm, and it UNDERSTATES the curse (critical
        # value 2.845 instead of 2.601 at df = 199), which makes the demonstration
        # weaker than the truth rather than stronger.
        winner = int(np.argmax(observed_t))
        naive_winner_rejections += int(scipy_stats.t.sf(observed_t[winner], df=RC_N_OBS - 1) <= alpha)

    return {
        "n_sim": n_sim,
        "alpha": alpha,
        "rejections": rejections,
        "bonferroni_rejections": bonferroni_rejections,
        "one_sided_bonferroni_rejections": one_sided_bonferroni_rejections,
        "naive_winner_rejections": naive_winner_rejections,
        "rc_only": rc_only,
        "oriented_bonferroni_only": oriented_bonferroni_only,
        "mean_p_value": float(p_values.mean()),
    }


class TestRealityCheckSizeAndPower:
    """7b.10a: the selection-aware construction, measured on both sides."""

    def test_size_is_controlled_under_the_null(self) -> None:
        study = _run_reality_check_study(effect=0.0, n_sim=RC_N_SIM)

        measured = _assert_fwer_not_inflated(
            study["rejections"], study["n_sim"], study["alpha"], "reality_check under H0"
        )
        print(
            f"\n[P7b Reality Check H0] size={measured:.4f} ({study['rejections']}/{study['n_sim']}, "
            f"alpha={study['alpha']}) | mean p-value={study['mean_p_value']:.4f} (uniform => ~0.5) | "
            f"naive one-sided winner's-curse test rejects {study['naive_winner_rejections']}/{study['n_sim']} "
            f"= {study['naive_winner_rejections'] / study['n_sim']:.4f}"
        )

        # Roughly uniform, checked loosely: the p-value is discrete on a grid of
        # 1/(B+1), so the mean is 0.5 only up to that granularity plus Monte Carlo.
        assert 0.35 < study["mean_p_value"] < 0.65, (
            f"the Reality Check p-value is not approximately uniform under H0 (mean "
            f"{study['mean_p_value']:.4f}) — the null is mislocated"
        )
        assert study["naive_winner_rejections"] > study["rejections"], (
            "the naive test that ignores selection did not over-reject relative to the Reality Check — "
            "without that contrast this study does not demonstrate the winner's curse it exists to remove"
        )

    def test_power_exceeds_the_union_bound_oriented_the_same_way(self) -> None:
        """Power against a correctly ORIENTED comparator, with the naive test reported.

        **Sidedness.** The Reality Check is one-sided GREATER, and the comparator
        this arm originally used was the TWO-SIDED Bonferroni: critical value 2.845
        against the correct 2.601 at df = 199, so part of the recorded margin was
        the orientation rather than the method. Measured both ways on the same
        draws, the one-sided union bound is the stronger comparator and the Reality
        Check still wins — that is what makes this assertion about selection
        accounting and not about a factor of two.

        **Why the naive winner's-curse test is REPORTED and not asserted against.**
        It is the more powerful test here, and necessarily so: it declines to
        correct for having selected, which is precisely how it buys the extra
        power. What it does not buy is size — the H0 arm measures it rejecting
        pure noise far above nominal. A size-controlling procedure cannot be
        required to out-power a procedure that controls nothing, so the naive
        comparison lives in the H0 arm, where the two are on equal terms, and its
        power appears here only so the whole picture is in one printed line.
        """
        study = _run_reality_check_study(effect=RC_INJECTED_EFFECT, n_sim=RC_N_SIM)

        power = study["rejections"] / study["n_sim"]
        bonferroni_power = study["bonferroni_rejections"] / study["n_sim"]
        oriented_bonferroni_power = study["one_sided_bonferroni_rejections"] / study["n_sim"]
        naive_power = study["naive_winner_rejections"] / study["n_sim"]
        print(
            f"\n[P7b Reality Check H1] power={power:.4f} vs one-sided Bonferroni="
            f"{oriented_bonferroni_power:.4f} (two-sided, the wrong orientation: {bonferroni_power:.4f}) | "
            f"naive one-sided winner's-curse test={naive_power:.4f} — reported only; it does not control size "
            f"(injected={RC_INJECTED_EFFECT:.6f}, S={RC_N_MODELS}, B={RC_N_BOOTSTRAP}, rho={RC_RHO}, "
            f"n_sim={study['n_sim']}) | paired: RC alone on {study['rc_only']} datasets, one-sided "
            f"Bonferroni alone on {study['oriented_bonferroni_only']}"
        )

        assert power > oriented_bonferroni_power, (
            f"the Reality Check ({power:.4f}) did not beat the one-sided union bound "
            f"({oriented_bonferroni_power:.4f}) against an injected best — accounting for selection is "
            "supposed to cost less power than Bonferroni, which is the only reason to run it instead"
        )
