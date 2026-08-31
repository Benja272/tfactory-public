"""P7b: Romano-Wolf / Westfall-Young procedure fidelity.

The oracle is split on purpose (design D10), and the split is the whole point of
this file:

- The **kernel** - order, successive maximum, ``>=`` count, ``+1/(B+1)``, cummax,
  unsort - is bound at ZERO tolerance against triplets frozen from `pyfixest`
  0.60.0 (`tests/fixtures/romano_wolf_pyfixest_0_60_0.json`). Exact float
  equality, because it is literally the same function; anything less would let a
  reordering or an off-by-one in the count pass as rounding.
- The **null** is NOT bound here. `pyfixest` is silent about how a null panel is
  generated, so the shared-index construction is bound by P7a's task 7a.1a (one
  row index per replicate, applied to every column) plus the N6 calibration study
  in `tests/calibration/test_p7b_power.py`. What this file asserts about the null
  is only that P7b CONSUMES P7a's generator and forks none of its own.
- The **one-sided** alternatives have no `pyfixest` oracle at all - it is `|t|`
  two-sided only - so they are checked against a hand transcription of
  Romano & Wolf (2005) Algorithm 4.1 written out in
  ``TestOneSidedMatchesAlgorithm41``.
"""

import io
import json
import tokenize
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import List, Tuple

import numpy as np
import pytest

from src.core.cache.algo_registry import registered_tokens
from src.simulation import hypothesis_families, multiple_testing, reality_check, westfall_young
from src.simulation.hypothesis_families import (
    BootstrapNullGenerator,
    HypothesisFamilies,
    default_block_size,
    draw_shared_row_index,
    replicate_rng,
)
from src.simulation.multiple_testing import StrategyValidator
from src.simulation.reality_check import reality_check_p_value
from src.simulation.romano_wolf import RomanoWolfProcedure, romano_wolf_stepdown
from src.simulation.westfall_young import WestfallYoungProcedure

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "romano_wolf_pyfixest_0_60_0.json"
ORACLE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
ORACLE_CASES = {case["name"]: case for case in ORACLE["cases"]}


def _executable_source(module: ModuleType) -> str:
    """A module's source with every comment and string literal removed.

    Source-level "this construction is gone" assertions have to look at code and
    only code. Docstrings in these modules name the deleted constructions on
    purpose — recording WHY the Gaussian copula and the per-column resampler were
    removed is the durable part of removing them — so a naive substring search over
    the raw file reports the documentation of the removal as the removal's failure.
    Stripping comments alone is not enough for the same reason.
    """
    kept: List[str] = []
    for token in tokenize.generate_tokens(io.StringIO(Path(module.__file__).read_text(encoding="utf-8")).readline):
        if token.type in (tokenize.COMMENT, tokenize.STRING):
            continue
        kept.append(token.string)
    return " ".join(kept)


def _correlated_panel(n_obs: int, n_strategies: int, rho: float, seed: int, effect: float = 0.0) -> np.ndarray:
    """An equicorrelated returns panel: one common factor plus idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(n_obs, 1))
    idiosyncratic = rng.normal(size=(n_obs, n_strategies))
    panel = 0.01 * (np.sqrt(rho) * common + np.sqrt(1.0 - rho) * idiosyncratic)
    panel[:, 0] += effect
    return panel


def _panel_for(returns: np.ndarray, n_bootstrap: int = 200, seed: int = 7, method: str = "residual_bootstrap"):
    return BootstrapNullGenerator(random_state=seed, use_gpu=False).generate_null_panel(
        returns_matrix=returns,
        hypothesis_family=HypothesisFamilies.returns_vs_zero(returns),
        n_bootstrap=n_bootstrap,
        method=method,
    )


class TestStepdownKernelReproducesThePyfixestOracle:
    """7b.1: the frozen triplets, at zero tolerance."""

    @pytest.mark.parametrize("case_name", sorted(ORACLE_CASES))
    def test_adjusted_p_values_are_bit_identical_to_the_reference(self, case_name: str) -> None:
        case = ORACLE_CASES[case_name]
        decision = romano_wolf_stepdown(
            test_statistics=np.asarray(case["t_stats"], dtype=float),
            null_statistics=np.asarray(case["boot_t_stats"], dtype=float),
            alternative="two-sided",
            alpha=0.05,
        )

        expected = np.asarray(case["p_adj"], dtype=float)
        assert np.array_equal(decision.adjusted_p_values, expected), (
            f"case {case_name}: the step-down kernel does not reproduce pyfixest "
            f"{ORACLE['oracle']['version']} EXACTLY. Max absolute gap "
            f"{np.max(np.abs(decision.adjusted_p_values - expected)):.3e}; the kernel is the same "
            "function, so any gap at all is a defect in the order / successive-max / count / "
            "cummax / unsort chain, not rounding."
        )

    def test_the_oracle_fixture_carries_its_own_provenance(self) -> None:
        # D8: a reviewer must be able to see where these numbers came from without
        # installing pyfixest, which is deliberately NOT a repository dependency.
        assert ORACLE["oracle"]["version"] == "0.60.0"
        assert "_get_rwolf_pval" in ORACLE["oracle"]["function_source"]
        assert "def main" in ORACLE["provenance"]["generator_script_source"]
        assert all(isinstance(case["seed"], int) for case in ORACLE["cases"])

    def test_pyfixest_is_not_a_repository_dependency(self) -> None:
        requirements = (Path(__file__).resolve().parents[2] / "requirements.txt").read_text(encoding="utf-8")
        assert "pyfixest" not in requirements.lower(), (
            "pyfixest leaked into requirements.txt — the fixture is frozen precisely so it never has to be installed"
        )

    @pytest.mark.parametrize("case_name", sorted(ORACLE_CASES))
    def test_adjusted_p_values_are_monotone_in_step_order(self, case_name: str) -> None:
        # The separate, weaker property (registry R#15.3). It is implied by the
        # exact match above, and kept standing on its own so a future change that
        # legitimately retires the fixture cannot silently drop monotonicity too.
        case = ORACLE_CASES[case_name]
        decision = romano_wolf_stepdown(
            test_statistics=np.asarray(case["t_stats"], dtype=float),
            null_statistics=np.asarray(case["boot_t_stats"], dtype=float),
            alternative="two-sided",
            alpha=0.05,
        )
        in_step_order = decision.adjusted_p_values[decision.order]
        assert np.all(np.diff(in_step_order) >= 0.0), (
            f"case {case_name}: adjusted p-values decrease along the step order, so the cummax did not run"
        )

    def test_no_adjusted_p_value_can_be_exactly_zero(self) -> None:
        # DG1: the +1/(B+1) convention is the shared primitive's, not a local one.
        case = ORACLE_CASES["correlated_h1_S10_B999"]
        decision = romano_wolf_stepdown(
            test_statistics=np.asarray(case["t_stats"], dtype=float) * 50.0,
            null_statistics=np.asarray(case["boot_t_stats"], dtype=float),
            alternative="two-sided",
            alpha=0.05,
        )
        assert np.min(decision.adjusted_p_values) == pytest.approx(1.0 / 1000.0)


def _algorithm_4_1_transcription(
    test_statistics: np.ndarray, null_statistics: np.ndarray, alpha: float, greater: bool
) -> Tuple[List[float], List[int]]:
    """Romano & Wolf (2005), Algorithm 4.1, ONE-SIDED, transcribed by hand.

    Transcribed from the paper's statement rather than from the production code, so
    it is an independent check and not a restatement. `pyfixest` cannot serve here:
    its kernel takes `np.abs` of both arguments and is two-sided only.

    The paper, for the "greater" direction (the "less" direction is the mirror
    image, with every maximum replaced by a minimum and every ">" by "<"):

        Relabel the hypotheses so that the SIGNED statistics are in descending
        order, t_(1) >= t_(2) >= ... >= t_(S). No absolute value is taken: a
        one-sided procedure must not treat a large negative statistic as evidence.

        Step 1. Let c_1 be the (1 - alpha) quantile of the distribution of
                max_{s in {1,...,S}} t*_s. If t_(1) <= c_1, reject nothing and stop.
                Otherwise reject H_(1) and continue.

        Step j. Let c_j be the (1 - alpha) quantile of the distribution of
                max_{s in {(j),...,(S)}} t*_s, the maximum taken over the
                hypotheses NOT YET rejected. If t_(j) <= c_j, stop. Otherwise
                reject H_(j) and continue.

    The quantile is realised as the order statistic that makes the decision agree
    exactly with the ``(count + 1) / (B + 1)`` p-value: reject when the statistic
    strictly exceeds the (k+1)-th most extreme null draw, where k is the largest
    count whose p-value still clears alpha. Written out here independently so the
    transcription does not borrow production's helper.

    Returns the critical values and the rejected hypotheses, both in ORIGINAL
    hypothesis order (rejections as a sorted list of original indices).
    """
    n_bootstrap, n_hypotheses = null_statistics.shape

    admissible_counts = [count for count in range(n_bootstrap + 1) if (count + 1) / (n_bootstrap + 1) <= alpha]
    k = max(admissible_counts) if admissible_counts else -1

    if greater:
        step_order = list(np.argsort(test_statistics)[::-1])
    else:
        step_order = list(np.argsort(test_statistics))

    critical_values = [float("nan")] * n_hypotheses
    rejected: List[int] = []

    for step in range(n_hypotheses):
        remaining = step_order[step:]
        if greater:
            extremes = [max(null_statistics[b, s] for s in remaining) for b in range(n_bootstrap)]
            extremes.sort(reverse=True)
            critical = extremes[k] if k >= 0 else float("inf")
            reject = test_statistics[step_order[step]] > critical
        else:
            extremes = [min(null_statistics[b, s] for s in remaining) for b in range(n_bootstrap)]
            extremes.sort()
            critical = extremes[k] if k >= 0 else float("-inf")
            reject = test_statistics[step_order[step]] < critical

        critical_values[step_order[step]] = critical
        if not reject:
            break
        rejected.append(step_order[step])

    return critical_values, sorted(rejected)


class TestOneSidedMatchesAlgorithm41:
    """7b.1a: GREATER and LESS use the SIGNED maximum, checked against the paper."""

    @staticmethod
    def _case(seed: int, n_hypotheses: int = 6, n_bootstrap: int = 199, effect: float = 2.6):
        rng = np.random.default_rng(seed)
        common = rng.normal(size=(n_bootstrap, 1))
        null_statistics = np.sqrt(0.5) * common + np.sqrt(0.5) * rng.normal(size=(n_bootstrap, n_hypotheses))
        test_statistics = rng.normal(size=n_hypotheses)
        test_statistics[:2] += effect
        return test_statistics, null_statistics

    @pytest.mark.parametrize("seed", [11, 12, 13])
    def test_greater_reproduces_the_hand_transcription(self, seed: int) -> None:
        test_statistics, null_statistics = self._case(seed)
        alpha = 0.05

        expected_critical, expected_rejected = _algorithm_4_1_transcription(
            test_statistics, null_statistics, alpha, greater=True
        )
        decision = romano_wolf_stepdown(test_statistics, null_statistics, alternative="greater", alpha=alpha)

        np.testing.assert_allclose(decision.critical_values, expected_critical, rtol=0, atol=0)
        assert sorted(np.where(decision.rejected)[0].tolist()) == expected_rejected

    @pytest.mark.parametrize("seed", [21, 22, 23])
    def test_less_reproduces_the_hand_transcription(self, seed: int) -> None:
        test_statistics, null_statistics = self._case(seed, effect=-2.6)
        alpha = 0.05

        expected_critical, expected_rejected = _algorithm_4_1_transcription(
            test_statistics, null_statistics, alpha, greater=False
        )
        decision = romano_wolf_stepdown(test_statistics, null_statistics, alternative="less", alpha=alpha)

        np.testing.assert_allclose(decision.critical_values, expected_critical, rtol=0, atol=0)
        assert sorted(np.where(decision.rejected)[0].tolist()) == expected_rejected

    def test_greater_does_not_reject_a_large_negative_statistic(self) -> None:
        # The behaviour that separates a signed maximum from an absolute one: a
        # hypothesis whose statistic is extremely negative is evidence AGAINST the
        # "greater" alternative and must never be rejected by it, however extreme.
        rng = np.random.default_rng(31)
        null_statistics = rng.normal(size=(499, 4))
        test_statistics = np.array([-9.0, -0.1, 0.0, 0.2])

        decision = romano_wolf_stepdown(test_statistics, null_statistics, alternative="greater", alpha=0.05)
        assert 0 not in np.where(decision.rejected)[0].tolist()

        two_sided = romano_wolf_stepdown(test_statistics, null_statistics, alternative="two-sided", alpha=0.05)
        assert 0 in np.where(two_sided.rejected)[0].tolist(), (
            "the two-sided procedure should reject the -9.0 statistic; if it does not, this test no "
            "longer demonstrates that the one-sided procedure is signed"
        )


class TestUntestedHypothesesKeepNaNCriticalValues:
    """7b.2 / 7b.7: an early-terminating step-down never writes a silent 0.0."""

    @staticmethod
    def _early_stop_case():
        rng = np.random.default_rng(41)
        null_statistics = rng.normal(size=(999, 5))
        # Nothing extreme: step 0 fails, so steps 1..4 are never computed.
        test_statistics = np.array([0.10, 0.05, 0.0, -0.05, -0.10])
        return test_statistics, null_statistics

    def test_critical_values_after_the_stop_are_nan_not_zero(self) -> None:
        test_statistics, null_statistics = self._early_stop_case()
        decision = romano_wolf_stepdown(test_statistics, null_statistics, alternative="two-sided", alpha=0.05)

        assert not np.any(decision.rejected), "the case is only meaningful if the step-down stops at step 0"
        computed = ~np.isnan(decision.critical_values)
        assert computed.sum() == 1, (
            f"the step-down stopped at step 0 but wrote {computed.sum()} critical values — "
            "entries for hypotheses that were never tested must stay NaN"
        )
        untested = decision.critical_values[~computed]
        assert np.all(np.isnan(untested))
        assert not np.any(untested == 0.0)

    def test_the_procedure_surfaces_the_same_nan_discipline(self) -> None:
        test_statistics, null_statistics = self._early_stop_case()
        result = RomanoWolfProcedure(alpha=0.05).stepdown_procedure(
            test_statistics, null_statistics, alternative="two-sided"
        )
        assert np.isnan(result.critical_values).sum() == 4
        assert 0.0 not in result.critical_values.tolist()

    def test_a_full_walk_leaves_no_nan_behind(self) -> None:
        # The complement: when every step IS taken, every critical value is real.
        rng = np.random.default_rng(42)
        null_statistics = rng.normal(size=(999, 4))
        test_statistics = np.array([12.0, 11.0, 10.0, 9.0])

        decision = romano_wolf_stepdown(test_statistics, null_statistics, alternative="two-sided", alpha=0.05)
        assert np.all(decision.rejected)
        assert not np.any(np.isnan(decision.critical_values))

    def test_critical_values_are_non_increasing_along_the_step_order(self) -> None:
        rng = np.random.default_rng(43)
        null_statistics = rng.normal(size=(999, 6))
        test_statistics = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0])

        decision = romano_wolf_stepdown(test_statistics, null_statistics, alternative="two-sided", alpha=0.05)
        in_step_order = decision.critical_values[decision.order]
        assert np.all(np.diff(in_step_order) <= 1e-12)

    # B = 199 with no failed replicate puts the p-value grid at k/200, so these are
    # the alphas that land EXACTLY on a grid point plus the two floats either side
    # of one. The boundary is the only place a closed-form budget
    # (`alpha * (n_valid + 1) - 1`) and the enumerated one can disagree, and
    # 0.005 = 1/200 is the attainable floor itself.
    _GRID_ALPHAS = (0.005, 0.05, 0.1, 0.25)
    _BOUNDARY_ALPHAS = _GRID_ALPHAS + (
        float(np.nextafter(0.05, 0.0)),
        float(np.nextafter(0.05, 1.0)),
        float(np.nextafter(0.005, 0.0)),
    )

    @pytest.mark.parametrize("alpha", _BOUNDARY_ALPHAS)
    def test_the_critical_value_and_the_adjusted_p_value_agree_on_every_decision(self, alpha: float) -> None:
        # The two are computed from the same counting convention on purpose: a
        # quantile with linear interpolation would let `t > c` and `p_adj <= alpha`
        # disagree at the boundary, and then the result would carry two different
        # answers to the same question.
        rng = np.random.default_rng(44)
        for trial in range(25):
            null_statistics = rng.normal(size=(199, 5))
            test_statistics = rng.normal(size=5) + rng.uniform(0.0, 3.0)
            decision = romano_wolf_stepdown(test_statistics, null_statistics, alternative="two-sided", alpha=alpha)

            from_p_values = decision.adjusted_p_values <= alpha
            assert np.array_equal(decision.rejected, from_p_values), (
                f"trial {trial} at alpha={alpha!r}: the critical-value decision and the adjusted p-value "
                f"disagree — rejected={decision.rejected}, p_adj={decision.adjusted_p_values}"
            )

    def test_an_alpha_below_the_attainable_floor_rejects_nothing(self) -> None:
        # 1/(B + 1) is the smallest p-value 199 replicates can produce, so an alpha
        # under it is not a stricter test — it is an unreachable one, and the
        # critical value has to say so rather than index off the end of the order
        # statistic.
        rng = np.random.default_rng(45)
        decision = romano_wolf_stepdown(
            rng.normal(size=5) + 6.0, rng.normal(size=(199, 5)), alternative="two-sided", alpha=0.004
        )
        assert not np.any(decision.rejected)
        assert np.isinf(decision.critical_values[decision.order[0]])


class TestStudentizationConsumesTheP7aPanel:
    """7b.5 / 7b.6: the observed side comes from the panel, never recomputed."""

    def test_the_procedure_reads_the_panels_observed_and_null_sides(self) -> None:
        returns = _correlated_panel(n_obs=150, n_strategies=5, rho=0.6, seed=101, effect=0.004)
        panel = _panel_for(returns, n_bootstrap=999, seed=5)

        from_panel = RomanoWolfProcedure(alpha=0.05).stepdown_from_panel(panel, alternative="two-sided")
        from_arrays = RomanoWolfProcedure(alpha=0.05).stepdown_procedure(
            panel.observed_statistics, panel.studentized_null_statistics, alternative="two-sided"
        )

        np.testing.assert_array_equal(from_panel.adjusted_p_values, from_arrays.adjusted_p_values)
        np.testing.assert_array_equal(from_panel.critical_values, from_arrays.critical_values)

    def test_the_observed_statistic_is_theta_hat_over_sigma_hat(self) -> None:
        returns = _correlated_panel(n_obs=150, n_strategies=5, rho=0.6, seed=102, effect=0.003)
        panel = _panel_for(returns, n_bootstrap=999, seed=6)

        expected = returns.mean(axis=0) / (returns.std(axis=0, ddof=1) / np.sqrt(returns.shape[0]))
        np.testing.assert_allclose(panel.observed_statistics, expected, rtol=1e-12)

        result = RomanoWolfProcedure(alpha=0.05).stepdown_from_panel(panel, alternative="two-sided")
        np.testing.assert_allclose(result.observed_statistics, expected, rtol=1e-12)

    def test_the_null_side_is_located_at_zero_not_at_the_observed_estimate(self) -> None:
        # The Eq-5 contract, restated from the consumer's side: if P7b ever
        # re-centered the panel it would double-subtract and park the null at
        # -t_observed.
        returns = _correlated_panel(n_obs=200, n_strategies=4, rho=0.5, seed=103, effect=0.006)
        panel = _panel_for(returns, n_bootstrap=2000, seed=7)

        location = panel.studentized_null_statistics.mean(axis=0)
        assert np.all(np.abs(location) < 0.15), f"the null is not located at 0: column means {location}"

    def test_the_validator_routes_romano_wolf_through_the_panel(self) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=104, effect=0.004)
        validator = StrategyValidator(alpha=0.05, method="romano_wolf", n_bootstrap=999, use_gpu=False, random_state=11)
        result = validator.validate_strategy_returns(returns_matrix=returns)

        panel = validator.last_null_panel
        assert panel is not None
        expected = RomanoWolfProcedure(alpha=0.05).stepdown_from_panel(panel, alternative="two-sided")
        np.testing.assert_array_equal(result.original_result.adjusted_p_values, expected.adjusted_p_values)


class TestWestfallYoungIsATrueStudentizedMaxT:
    """7b.3 / 7b.8: the copula is gone; the null comes from P7a's generator."""

    def test_the_gaussian_copula_and_the_rank_correlation_fallback_are_gone(self) -> None:
        code = _executable_source(westfall_young)

        for banned in (
            "_rank_correlation_estimate",
            "multivariate_normal",
            "_generate_correlated_resamples",
            "_bootstrap_correlation_estimate",
        ):
            assert banned not in code, (
                f"westfall_young.py still contains {banned} — the Westfall-Young null must come from "
                "resampled data with shared row indices, never from an assumed correlation value"
            )

    def test_westfall_young_forks_no_null_of_its_own(self) -> None:
        code = _executable_source(westfall_young).split("class AdaptiveFDRProcedure")[0]

        for banned in ("np . random . uniform", "np . random . choice", "rng . integers", "default_rng"):
            assert banned not in code, (
                f"WestfallYoungProcedure draws its own resamples ({banned}) instead of consuming the "
                "P7a shared-index panel"
            )

    def test_the_procedure_requires_a_shared_index_panel(self) -> None:
        with pytest.raises(TypeError):
            WestfallYoungProcedure(alpha=0.05).maxt_procedure(np.array([0.1, 0.2]))  # type: ignore[arg-type]

    def test_free_step_down_maxt_equals_the_shared_romano_wolf_kernel(self) -> None:
        # Westfall-Young's free step-down maxT and Romano-Wolf's step-down are the
        # same procedure on studentized statistics; asserting the identity is what
        # proves WY is a true maxT rather than a second, differently-wrong kernel.
        returns = _correlated_panel(n_obs=150, n_strategies=6, rho=0.7, seed=201, effect=0.005)
        panel = _panel_for(returns, n_bootstrap=999, seed=21)

        wy = WestfallYoungProcedure(alpha=0.05, method="free_step_down").maxt_procedure(panel, alternative="two-sided")
        rw = RomanoWolfProcedure(alpha=0.05).stepdown_from_panel(panel, alternative="two-sided")

        np.testing.assert_array_equal(wy.adjusted_p_values, rw.adjusted_p_values)
        assert wy.rejected_hypotheses == rw.rejected_hypotheses

    def test_single_step_maxt_is_never_more_powerful_than_the_free_step_down(self) -> None:
        returns = _correlated_panel(n_obs=150, n_strategies=6, rho=0.7, seed=202, effect=0.006)
        panel = _panel_for(returns, n_bootstrap=999, seed=22)

        single = WestfallYoungProcedure(alpha=0.05, method="single_step").maxt_procedure(panel)
        stepped = WestfallYoungProcedure(alpha=0.05, method="free_step_down").maxt_procedure(panel)

        assert np.all(single.adjusted_p_values >= stepped.adjusted_p_values - 1e-15)
        assert set(single.rejected_hypotheses) <= set(stepped.rejected_hypotheses)

    def test_single_step_in_the_less_direction_is_the_mirror_of_greater(self) -> None:
        # The LESS branch takes the signed MINIMUM over all hypotheses and rejects
        # below the critical value; sign-flipping the panel must therefore turn a
        # GREATER run into exactly the LESS run on the flipped data. Nothing else in
        # the suite walks that branch.
        returns = _correlated_panel(n_obs=150, n_strategies=6, rho=0.7, seed=203, effect=0.006)
        panel = _panel_for(returns, n_bootstrap=999, seed=23)
        flipped = replace(
            panel,
            observed_statistics=-panel.observed_statistics,
            null_statistics=-np.asarray(panel.null_statistics),
        )

        greater = WestfallYoungProcedure(alpha=0.05, method="single_step").maxt_procedure(panel, alternative="greater")
        less = WestfallYoungProcedure(alpha=0.05, method="single_step").maxt_procedure(flipped, alternative="less")

        np.testing.assert_allclose(less.adjusted_p_values, greater.adjusted_p_values, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(less.critical_values, -greater.critical_values, rtol=0.0, atol=0.0)
        assert less.rejected_hypotheses == greater.rejected_hypotheses

    def test_min_p_is_documented_as_out_of_scope_rather_than_half_built(self) -> None:
        docstring = westfall_young.__doc__ or ""
        assert "minP" in docstring, (
            "the module docstring must record the D10 decision that WY minP is out of scope, so the "
            "absence is a decision rather than an oversight"
        )
        code = _executable_source(westfall_young)
        assert "def _min_p" not in code and "def minp" not in code.lower()


class TestPowerIsNeverEstimatedFromNullDraws:
    """7b.9 / D8: the library reports no power; the calibration study measures it."""

    def test_romano_wolf_reports_no_power_estimate(self) -> None:
        rng = np.random.default_rng(51)
        result = RomanoWolfProcedure(alpha=0.05).stepdown_procedure(
            rng.normal(size=5) + 2.0, rng.normal(size=(999, 5)), alternative="two-sided"
        )
        assert result.power_estimate is None, (
            "power was estimated from null draws again — the rejection rate of a NULL distribution is a "
            "size, not a power, and reporting it as power is the defect D8 removes"
        )

    def test_westfall_young_reports_no_power_estimate(self) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=52, effect=0.004)
        panel = _panel_for(returns, n_bootstrap=999, seed=52)
        result = WestfallYoungProcedure(alpha=0.05).maxt_procedure(panel)
        assert result.power_estimate is None

    def test_no_fabricated_power_key_reaches_the_summary(self) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=53, effect=0.004)
        validator = StrategyValidator(alpha=0.05, method="romano_wolf", n_bootstrap=999, use_gpu=False, random_state=13)
        result = validator.validate_strategy_returns(returns_matrix=returns)
        assert "estimated_power" not in result.summary_statistics

    def test_the_power_estimator_is_gone_from_both_modules(self) -> None:
        assert not hasattr(RomanoWolfProcedure, "_estimate_power")
        assert not hasattr(WestfallYoungProcedure, "_estimate_power")


class TestAlphaOutsideTheUnitIntervalIsRefusedByName:
    """JD round 1 (e): alpha = 1.0 used to index off the end of the order statistic.

    ``_rejection_count_budget`` admits every count when alpha is 1.0, so the budget
    equals ``n_valid`` and ``ordered[budget]`` runs one past the last element. An
    IndexError from inside a critical-value computation tells the caller nothing
    about what it did wrong; alpha is a probability and the refusal has to say so.
    """

    @staticmethod
    def _draws():
        rng = np.random.default_rng(71)
        return rng.normal(size=5) + 2.0, rng.normal(size=(199, 5))

    @pytest.mark.parametrize("alpha", [1.0, 1.5, 0.0, -0.01])
    def test_the_kernel_refuses_an_alpha_that_is_not_a_probability(self, alpha: float) -> None:
        statistics, nulls = self._draws()
        with pytest.raises(ValueError, match="alpha"):
            romano_wolf_stepdown(statistics, nulls, alternative="two-sided", alpha=alpha)

    @pytest.mark.parametrize("alpha", [1.0, 0.0])
    def test_the_romano_wolf_procedure_refuses_it_at_construction(self, alpha: float) -> None:
        with pytest.raises(ValueError, match="alpha"):
            RomanoWolfProcedure(alpha=alpha)

    @pytest.mark.parametrize("alpha", [1.0, 0.0])
    def test_the_westfall_young_procedure_refuses_it_at_construction(self, alpha: float) -> None:
        with pytest.raises(ValueError, match="alpha"):
            WestfallYoungProcedure(alpha=alpha)

    def test_an_alpha_inside_the_interval_is_still_accepted(self) -> None:
        statistics, nulls = self._draws()
        assert romano_wolf_stepdown(statistics, nulls, alternative="two-sided", alpha=0.5).alpha == 0.5
        assert RomanoWolfProcedure(alpha=0.999).alpha == 0.999
        assert WestfallYoungProcedure(alpha=0.001).alpha == 0.001


class TestP7bCacheTokens:
    """7b.10: the procedures carry their own cache tokens."""

    def test_rw_studentized_and_wy_maxt_are_registered(self) -> None:
        import src.simulation  # noqa: F401  (the package's __init__ is the call site)

        tokens = {token.name: token.version for token in registered_tokens()}
        assert tokens.get("rw_studentized") == "v1"
        assert tokens.get("wy_maxt") == "v1"

    def test_the_reality_check_token_is_registered_too(self) -> None:
        # The Reality Check is its own construction with its own cached artifacts,
        # so it needs its own token or a cache entry from before it existed would be
        # served for a call that now runs a different test (EC4/D3).
        import src.simulation  # noqa: F401

        tokens = {token.name: token.version for token in registered_tokens()}
        assert tokens.get("reality_check_spa") == "v1", (
            "src/simulation must register the Reality Check's cache token at import time — "
            f"registered tokens: {sorted(tokens)}"
        )


class TestNullMeanIsRealSupport:
    """Manifest extension: a non-zero null value is derived, not refused."""

    def test_a_non_zero_null_mean_is_accepted_end_to_end(self) -> None:
        rng = np.random.default_rng(61)
        returns = 0.02 + 0.01 * rng.normal(size=(200, 4))
        validator = StrategyValidator(alpha=0.05, method="romano_wolf", n_bootstrap=999, use_gpu=False, random_state=61)

        result = validator.validate_strategy_returns(returns_matrix=returns, null_mean=0.02)

        panel = validator.last_null_panel
        assert panel is not None
        expected = (returns.mean(axis=0) - 0.02) / (returns.std(axis=0, ddof=1) / np.sqrt(200))
        np.testing.assert_allclose(panel.observed_statistics, expected, rtol=1e-10)
        assert result.original_result.num_hypotheses == 4

    def test_the_null_side_stays_located_at_zero_for_a_non_zero_null_mean(self) -> None:
        # Eq. 5 centers on theta-hat, not on the hypothesised value, so the null
        # does NOT move when the null value does. The observed side moves; that is
        # the whole difference.
        rng = np.random.default_rng(62)
        returns = 0.02 + 0.01 * rng.normal(size=(200, 4))
        generator = BootstrapNullGenerator(random_state=62, use_gpu=False)

        at_zero = generator.generate_null_panel(
            returns_matrix=returns,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(returns, null_mean=0.0),
            n_bootstrap=400,
        )
        at_two_percent = generator.generate_null_panel(
            returns_matrix=returns,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(returns, null_mean=0.02),
            n_bootstrap=400,
        )

        np.testing.assert_array_equal(at_zero.studentized_null_statistics, at_two_percent.studentized_null_statistics)
        assert np.all(at_two_percent.observed_statistics < at_zero.observed_statistics)

    def test_the_family_carries_its_null_values_as_data_not_as_a_parsed_string(self) -> None:
        rng = np.random.default_rng(63)
        returns = 0.01 * rng.normal(size=(80, 3))
        family = HypothesisFamilies.returns_vs_zero(returns, null_mean=0.005)
        np.testing.assert_allclose(family.null_values, np.full(3, 0.005))

    def test_the_refusal_message_no_longer_blames_a_hardcoded_null_mean(self) -> None:
        rng = np.random.default_rng(64)
        returns = 0.01 * rng.normal(size=(80, 3))
        family = HypothesisFamilies.returns_vs_zero(returns)
        centered = returns - returns.mean(axis=0)

        with pytest.raises(ValueError) as excinfo:
            BootstrapNullGenerator(random_state=64, use_gpu=False).generate_null_panel(
                returns_matrix=centered, hypothesis_family=family, n_bootstrap=20
            )
        assert "hardcoded to 0" not in str(excinfo.value)
        assert "centered" in str(excinfo.value)


class TestLastNullPanelIsClearedAtEntry:
    """Manifest extension: a failed run must not leave the previous run's panel."""

    def test_a_raise_inside_the_correction_leaves_no_stale_panel(self, monkeypatch: pytest.MonkeyPatch) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=71, effect=0.004)
        validator = StrategyValidator(alpha=0.05, method="romano_wolf", n_bootstrap=999, use_gpu=False, random_state=71)

        validator.validate_strategy_returns(returns_matrix=returns)
        assert validator.last_null_panel is not None

        def _boom(*args: object, **kwargs: object) -> None:
            raise RuntimeError("correction exploded")

        monkeypatch.setattr(validator.controller, "control_error_rate", _boom)
        with pytest.raises(RuntimeError, match="correction exploded"):
            validator.validate_strategy_returns(returns_matrix=returns)

        assert validator.last_null_panel is None, (
            "a failed run left the PREVIOUS run's panel in place — a caller reading last_null_panel after "
            "the failure would take it for the current one"
        )

    def test_an_input_rejection_before_the_panel_also_clears_it(self) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=72, effect=0.004)
        validator = StrategyValidator(alpha=0.05, method="romano_wolf", n_bootstrap=999, use_gpu=False, random_state=72)
        validator.validate_strategy_returns(returns_matrix=returns)

        with pytest.raises(ValueError, match="minimum 30 observations"):
            validator.validate_strategy_returns(returns_matrix=returns[:10])
        assert validator.last_null_panel is None


class TestLayoutLengthMismatchIsNamed:
    """Manifest extension: a wrong column count dies with a message, not a broadcast."""

    @pytest.mark.parametrize("family_name", ["pairwise", "best_vs_rest"])
    def test_a_matrix_with_the_wrong_column_count_raises_a_named_guard(self, family_name: str) -> None:
        rng = np.random.default_rng(81)
        built_from = 0.01 * rng.normal(size=(90, 5))
        handed_over = 0.01 * rng.normal(size=(90, 3))

        if family_name == "pairwise":
            family = HypothesisFamilies.pairwise_comparisons(built_from)
        else:
            family = HypothesisFamilies.best_vs_rest(built_from)

        with pytest.raises(ValueError) as excinfo:
            BootstrapNullGenerator(random_state=81, use_gpu=False).generate_null_panel(
                returns_matrix=handed_over, hypothesis_family=family, n_bootstrap=20
            )

        message = str(excinfo.value)
        assert "could not be broadcast" not in message and "operands" not in message, (
            f"the layout mismatch still surfaces as a raw numpy broadcast error: {message}"
        )
        assert "hypothes" in message.lower()
        assert family.name in message


class TestTheOrphanParallelResamplerIsGone:
    """Manifest extension: the per-column dual path is deleted, not merely unused."""

    def test_parallel_bootstrap_resampling_no_longer_exists(self) -> None:
        from src.simulation.advanced_optimization import ParallelBootstrapEngine

        assert not hasattr(ParallelBootstrapEngine, "parallel_bootstrap_resampling")

    def test_nothing_in_the_package_calls_it(self) -> None:
        package_root = Path(hypothesis_families.__file__).resolve().parent
        offenders = []
        for path in sorted(package_root.rglob("*.py")):
            tokens = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline)
            code = " ".join(token.string for token in tokens if token.type not in (tokenize.COMMENT, tokenize.STRING))
            if "parallel_bootstrap_resampling" in code:
                offenders.append(path.name)
        assert offenders == [], f"parallel_bootstrap_resampling survives in {offenders}"


class TestCircularBlockBootstrap:
    """7b.10b: wrapped blocks, so no row is under-covered."""

    def test_every_row_is_covered_by_the_same_number_of_block_positions(self) -> None:
        n_obs = 200
        block_size = default_block_size(n_obs)
        starts = np.arange(n_obs)
        coverage = np.zeros(n_obs, dtype=int)
        for start in starts:
            coverage[(start + np.arange(block_size)) % n_obs] += 1

        assert len(set(coverage.tolist())) == 1, (
            "the block scheme still under-covers the edges, so a replicate's mean is a re-weighted "
            "sample mean rather than theta-hat"
        )

    def test_the_emitted_index_stream_wraps(self) -> None:
        n_obs = 60
        block_size = default_block_size(n_obs)
        seen_wrap = False
        for replicate in range(200):
            index = draw_shared_row_index(replicate_rng(1234, replicate), n_obs, "block_bootstrap", block_size)
            assert index.min() >= 0 and index.max() < n_obs
            # A wrapped block is one whose consecutive positions step from a high
            # index back to a low one inside a single block.
            blocks = index[: (len(index) // block_size) * block_size].reshape(-1, block_size)
            if blocks.size and np.any(np.diff(blocks, axis=1) < 0):
                seen_wrap = True
        assert seen_wrap, "no block ever wrapped — the scheme is still the moving-block one"

    def test_block_starts_cover_the_whole_index_range(self) -> None:
        # The moving-block scheme could never start a block in the last b-1 rows.
        n_obs = 60
        block_size = default_block_size(n_obs)
        starts = set()
        for replicate in range(400):
            index = draw_shared_row_index(replicate_rng(99, replicate), n_obs, "block_bootstrap", block_size)
            starts.add(int(index[0]))
        assert max(starts) > n_obs - block_size, (
            f"no block ever started past row {n_obs - block_size} — the starts are still drawn on [0, n-b]"
        )

    def test_the_block_null_is_now_located_as_tightly_as_the_residual_null(self) -> None:
        returns = _correlated_panel(n_obs=200, n_strategies=4, rho=0.4, seed=91)
        family = HypothesisFamilies.returns_vs_zero(returns)
        generator = BootstrapNullGenerator(random_state=91, use_gpu=False)

        block = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=4000, method="block_bootstrap"
        )
        residual = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=4000, method="residual_bootstrap"
        )

        # The moving-block displacement had sd sqrt(2b/3n) = 0.19 t-units at this
        # n; the circular scheme removes it, so the block null must now sit inside
        # the same Monte-Carlo-only band the residual null does.
        monte_carlo_band = 5.0 / np.sqrt(4000) + 0.15
        block_location = np.abs(block.studentized_null_statistics.mean(axis=0))
        residual_location = np.abs(residual.studentized_null_statistics.mean(axis=0))

        assert np.all(block_location < monte_carlo_band), f"block null still displaced: {block_location}"
        assert np.all(residual_location < monte_carlo_band)


class TestRealityCheckIsItsOwnConstruction:
    """7b.10a: White (2000) / Hansen (2005), never blended with the Eq-5 panel."""

    def test_it_reports_one_p_value_for_the_whole_family(self) -> None:
        rng = np.random.default_rng(111)
        differentials = 0.01 * rng.normal(size=(200, 8))
        result = reality_check_p_value(differentials, n_bootstrap=499, random_state=111)

        assert isinstance(result.p_value, float)
        assert 0.0 < result.p_value <= 1.0
        assert result.n_models == 8
        assert 0 <= result.selected_index < 8

    def test_the_argmax_is_re_selected_on_every_replicate(self) -> None:
        # The defining difference from the frozen-winner family: the null is the
        # distribution of the MAXIMUM, so the column achieving it must be free to
        # change from replicate to replicate.
        rng = np.random.default_rng(112)
        differentials = 0.01 * rng.normal(size=(200, 8))
        result = reality_check_p_value(differentials, n_bootstrap=499, random_state=112)

        assert len(np.unique(result.null_argmax)) > 1, (
            "every replicate's maximum came from the same column — the argmax was frozen, which is the "
            "best-vs-rest construction, not the Reality Check"
        )

    def test_the_observed_estimate_is_never_subtracted_from_the_maximum(self) -> None:
        # The invalid hybrid subtracted the OBSERVED max after maximizing, which
        # folds the null around zero and floors it at -t_observed. The valid
        # construction recenters each column BEFORE the maximum, so the null has no
        # such floor.
        rng = np.random.default_rng(113)
        differentials = 0.01 * rng.normal(size=(200, 6)) + 0.004
        result = reality_check_p_value(differentials, n_bootstrap=999, random_state=113)

        assert result.null_statistics.min() < 0.0, (
            "the null has a hard floor at 0 — the maximum was taken before the recentering, or the "
            "observed maximum was subtracted from it"
        )
        assert result.observed_statistic > 0.0

    def test_it_uses_one_shared_row_index_per_replicate(self) -> None:
        rng = np.random.default_rng(114)
        differentials = 0.01 * rng.normal(size=(120, 5))
        result = reality_check_p_value(differentials, n_bootstrap=64, random_state=114, method="residual_bootstrap")

        assert result.shared_row_indices.shape == (64, 120)
        for replicate in range(64):
            expected = draw_shared_row_index(
                replicate_rng(114, replicate), 120, "residual_bootstrap", default_block_size(120)
            )
            np.testing.assert_array_equal(result.shared_row_indices[replicate], expected)

    def test_it_does_not_route_through_the_eq5_panel(self) -> None:
        code = _executable_source(reality_check)
        assert "generate_null_panel" not in code and "SharedIndexNullPanel" not in code, (
            "the Reality Check routed through the Eq-5 panel — the two constructions cannot share a null"
        )

    def test_the_winners_curse_caveat_travels_with_both_constructions(self) -> None:
        assert "Reality Check" in (HypothesisFamilies.best_vs_rest.__doc__ or "")
        assert "winner" in (reality_check.__doc__ or "").lower()

    def test_a_studentized_and_an_unstudentized_variant_are_both_available(self) -> None:
        rng = np.random.default_rng(115)
        differentials = 0.01 * rng.normal(size=(150, 5)) + 0.002

        studentized = reality_check_p_value(differentials, n_bootstrap=299, random_state=115, studentized=True)
        plain = reality_check_p_value(differentials, n_bootstrap=299, random_state=115, studentized=False)

        assert studentized.method != plain.method
        assert studentized.studentized is True and plain.studentized is False

    def test_two_models_is_the_smallest_family_the_construction_accepts(self) -> None:
        # S = 2 is the boundary the guard admits, and the maximum over two columns
        # is still a maximum: the null has to be non-degenerate and the argmax has
        # to be free to land on either column.
        rng = np.random.default_rng(116)
        differentials = np.column_stack([0.01 * rng.normal(size=250) + 0.004, 0.01 * rng.normal(size=250)])
        result = reality_check_p_value(differentials, n_bootstrap=499, random_state=116)

        assert result.n_models == 2
        assert 0.0 < result.p_value <= 1.0
        assert float(np.std(result.null_statistics)) > 0.0
        assert len(np.unique(result.null_argmax)) == 2, (
            "with two comparable columns the replicate maximum never changed column — the argmax is frozen"
        )

    def test_the_studentized_variant_is_named_for_the_statistic_it_actually_computes(self) -> None:
        # It is White's studentized Reality Check, not Hansen's SPA: Hansen's
        # statistic truncates each column at max(0, .) before maximizing, and this
        # code does not. Naming it after SPA claims a construction that is absent.
        rng = np.random.default_rng(117)
        differentials = 0.01 * rng.normal(size=(150, 4)) + 0.002
        result = reality_check_p_value(differentials, n_bootstrap=199, random_state=117, studentized=True)

        assert result.method == reality_check.WHITE_RC_STUDENTIZED
        assert "hansen" not in result.method and "spa" not in result.method
        assert not hasattr(reality_check, "HANSEN_SPA_STUDENTIZED")

    def test_the_absent_truncation_is_documented_like_the_other_absent_variant(self) -> None:
        docstring = (reality_check.__doc__ or "").lower()
        assert "max(0" in docstring, (
            "the module documents Hansen's SPA_c recentering as not implemented but says nothing about the "
            "max(0, .) truncation that separates SPA from White's Reality Check — the omission a reader "
            "would otherwise assume is present"
        )

    def test_the_default_resampling_scheme_is_the_one_the_calibration_study_measured(self) -> None:
        # The default has to be the scheme whose size and power were measured
        # (tests/calibration/test_p7b_power.py), and the one the production panel
        # generator defaults to. A default nobody calibrated is a number with no
        # evidence behind it.
        rng = np.random.default_rng(118)
        differentials = 0.01 * rng.normal(size=(150, 4))
        result = reality_check_p_value(differentials, n_bootstrap=99, random_state=118)

        assert result.resampling_method == "residual_bootstrap"

    def test_the_block_scheme_is_still_available_on_request(self) -> None:
        rng = np.random.default_rng(119)
        differentials = 0.01 * rng.normal(size=(150, 4))
        result = reality_check_p_value(differentials, n_bootstrap=99, random_state=119, method="block_bootstrap")

        assert result.resampling_method == "block_bootstrap"
        assert float(np.std(result.null_statistics)) > 0.0


class TestRealityCheckRefusesTheOrderInvariantNull:
    """JD round 1 (a): the RC statistic is a column mean, so `permutation` is the
    same point-mass degeneracy `generate_null_panel` already refuses.

    A permutation reorders the rows of a column; a column mean does not move under
    a reordering, and the shared row index means every replicate reproduces every
    observed column mean EXACTLY. The recentred null is then identically 0 and the
    p-value is 1/(B+1) for any positive observed maximum — a guaranteed rejection
    dressed as a test.
    """

    @staticmethod
    def _noise():
        rng = np.random.default_rng(131)
        return 0.01 * rng.normal(size=(120, 4))

    def test_permutation_is_refused(self) -> None:
        with pytest.raises(ValueError, match="order-invariant"):
            reality_check_p_value(self._noise(), n_bootstrap=50, random_state=131, method="permutation")

    def test_the_refusal_names_the_degeneracy_rather_than_listing_the_methods(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            reality_check_p_value(self._noise(), n_bootstrap=50, random_state=131, method="permutation")

        message = str(excinfo.value).lower()
        assert "point mass" in message, (
            "the refusal has to say WHY permutation is inadmissible here — a caller told only that the "
            "method is not allowed will reach for it again on the next order-invariant statistic"
        )

    @pytest.mark.parametrize("method", ["residual_bootstrap", "block_bootstrap"])
    def test_the_variants_that_actually_move_the_mean_are_untouched(self, method: str) -> None:
        result = reality_check_p_value(self._noise(), n_bootstrap=199, random_state=131, method=method)

        assert result.resampling_method == method
        assert float(np.std(result.null_statistics)) > 0.0

    def test_an_unknown_method_still_gets_the_generic_refusal(self) -> None:
        with pytest.raises(ValueError, match="method must be one of"):
            reality_check_p_value(self._noise(), n_bootstrap=50, random_state=131, method="jackknife")


class TestRealityCheckDegenerateColumnsCostReplicatesNotTheFamily:
    """JD round 1 (b): the null side must skip a NaN column the way the observed
    side already does.

    The observed maximum is taken with ``nanargmax`` and skips a zero-variance
    column; the null maximum used ``np.max`` and propagated it, so ONE constant
    differential column — a model that tracks the benchmark exactly — turned every
    replicate maximum into NaN, every replicate into a failure, and the p-value
    into 1.0. That inverts this unit's own stated principle: a degenerate column
    costs replicates where it appears, it never decides the family.
    """

    def test_one_constant_column_does_not_silence_a_real_edge(self) -> None:
        rng = np.random.default_rng(141)
        differentials = np.column_stack(
            [
                np.zeros(200),  # a "model" that IS the benchmark: zero variance
                0.01 * rng.normal(size=200) + 0.006,  # a genuine edge
                0.01 * rng.normal(size=200),
            ]
        )

        result = reality_check_p_value(differentials, n_bootstrap=499, random_state=141)

        assert result.selected_index == 1
        assert result.p_value < 0.05, (
            "a single zero-variance column suppressed the whole family's evidence — the null maximum "
            "propagated its NaN instead of skipping it, exactly what the observed side does not do"
        )
        assert result.n_valid == 499, (
            f"the degenerate column cost {499 - result.n_valid} replicates it does not appear in"
        )
        assert 0 not in np.unique(result.null_argmax), "the degenerate column won a replicate's maximum"

    def test_the_degenerate_column_is_the_only_one_excluded(self) -> None:
        # Triangulation: the same data without the constant column must give the
        # same p-value, because a column that can never be the maximum cannot
        # change the maximum's distribution.
        rng = np.random.default_rng(142)
        real = np.column_stack([0.01 * rng.normal(size=200) + 0.005, 0.01 * rng.normal(size=200)])
        padded = np.column_stack([np.zeros(200), real])

        with_degenerate = reality_check_p_value(padded, n_bootstrap=299, random_state=142)
        without = reality_check_p_value(real, n_bootstrap=299, random_state=142)

        assert with_degenerate.p_value == without.p_value

    def test_every_column_degenerate_is_a_named_refusal(self) -> None:
        # Exact binary fractions, so every column's ddof=1 deviation is exactly 0
        # rather than the 1e-18 that a decimal constant accumulates over 150 rows.
        differentials = np.tile(np.array([0.0, 0.25, -0.5]), (150, 1))

        with pytest.raises(ValueError, match="zero variance"):
            reality_check_p_value(differentials, n_bootstrap=50, random_state=143)

    def test_a_single_observation_is_refused_for_being_a_single_observation(self) -> None:
        # n_obs = 1 used to die inside the block-size guard, which blamed a
        # parameter the caller never set for a matrix that has no variance at all.
        with pytest.raises(ValueError, match="observation"):
            reality_check_p_value(np.array([[0.01, 0.02]]), n_bootstrap=10, random_state=144)


class TestRealityCheckHoldsOneCodePathForEveryProblemSize:
    """JD round 1 (c): the (B, n, S) gather is chunked under P7a's memory budget.

    At the defaults with ten years of daily bars and twenty models the single
    allocation is 403 MB, and it grows with the product of all three. P7a fixed
    that shape of problem once (`NULL_PANEL_WORKING_SET_BYTES`, D6: one code path
    for every problem size); this module has to reuse it rather than re-derive it.
    """

    @staticmethod
    def _differentials():
        rng = np.random.default_rng(151)
        return 0.01 * rng.normal(size=(90, 6)) + 0.001

    def test_the_gather_is_sized_from_the_shared_memory_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: List[Tuple[int, int, int]] = []
        original = hypothesis_families.null_panel_chunk_size

        def spy(n_obs: int, n_columns: int, n_bootstrap: int) -> int:
            calls.append((n_obs, n_columns, n_bootstrap))
            return original(n_obs, n_columns, n_bootstrap)

        monkeypatch.setattr(reality_check, "null_panel_chunk_size", spy)
        reality_check_p_value(self._differentials(), n_bootstrap=64, random_state=151)

        assert calls == [(90, 6, 64)], (
            "the Reality Check materialised the whole (n_bootstrap, n_obs, n_models) gather in one "
            "allocation instead of deriving a chunk from the shared working-set budget"
        )

    def test_one_replicate_per_chunk_reproduces_the_default_chunking_bit_for_bit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Chunking is a memory strategy, never a statistical one — the P7a pattern.
        differentials = self._differentials()
        default = reality_check_p_value(differentials, n_bootstrap=64, random_state=151)

        monkeypatch.setattr(reality_check, "null_panel_chunk_size", lambda *_: 1)
        chunked = reality_check_p_value(differentials, n_bootstrap=64, random_state=151)

        assert chunked.p_value == default.p_value
        assert chunked.observed_statistic == default.observed_statistic
        np.testing.assert_array_equal(chunked.null_statistics, default.null_statistics)
        np.testing.assert_array_equal(chunked.null_argmax, default.null_argmax)
        np.testing.assert_array_equal(chunked.shared_row_indices, default.shared_row_indices)


class TestSupersededFwerTestIsAccountedFor:
    """7b.11: the old n_sim=100 / alpha+0.05 Type-I test is retired, not forgotten."""

    def test_the_superseded_type_i_test_is_gone(self) -> None:
        integration_test = (
            Path(__file__).resolve().parents[1] / "integration" / "test_romano_wolf_fwer_control.py"
        ).read_text(encoding="utf-8")
        assert "def test_type_i_error_rate_control" not in integration_test
        assert "test_p7b_power" in integration_test, (
            "the retired test must leave a pointer to the study that replaced it"
        )


class TestFamilyDefaultsStillFailClosed:
    """Guard: the new null_values field must not weaken the permutation guard."""

    def test_permutation_is_still_inadmissible_for_an_order_invariant_family(self) -> None:
        rng = np.random.default_rng(121)
        returns = 0.01 * rng.normal(size=(80, 3))
        family = HypothesisFamilies.returns_vs_zero(returns)

        with pytest.raises(ValueError, match="order-invariant"):
            BootstrapNullGenerator(random_state=121, use_gpu=False).generate_null_panel(
                returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="permutation"
            )

    def test_an_order_sensitive_family_still_admits_permutation(self) -> None:
        rng = np.random.default_rng(122)
        returns = 0.01 * rng.normal(size=(80, 3))
        family = replace(HypothesisFamilies.returns_vs_zero(returns), order_invariant_statistic=False)

        panel = BootstrapNullGenerator(random_state=122, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="permutation"
        )
        assert panel.method == "permutation"


class TestMultipleTestingSourceContract:
    """The consumer seam, asserted on the source so a regression is visible."""

    def test_the_unreachable_optimization_metrics_branch_is_gone(self) -> None:
        # `ParallelBootstrapEngine` never had a `last_metrics` attribute and has no
        # public attribute at all since P7b deleted its only method, so the
        # `hasattr` read was permanently false and the `device_used` recommendation
        # it fed was unreachable. Dead code that LOOKS like it reports GPU usage is
        # worse than no report: a reader trusts it to fire when the GPU is in play.
        code = _executable_source(multiple_testing)

        assert "last_metrics" not in code, (
            "the summary still reads ParallelBootstrapEngine.last_metrics, which nothing sets"
        )
        assert "device_used" not in code, (
            "the recommendation branch keyed on 'device_used' survives, and nothing can ever write that key"
        )

    def test_the_validator_clears_the_panel_before_it_does_any_work(self) -> None:
        source = Path(multiple_testing.__file__).read_text(encoding="utf-8")
        body = source.split("def validate_strategy_returns")[1]
        clear_position = body.index("self.last_null_panel = None")
        generate_position = body.index("generate_null_panel")
        assert clear_position < generate_position, (
            "last_null_panel is cleared after the panel is generated — a run that raises during "
            "generation would still expose the previous run's panel"
        )
