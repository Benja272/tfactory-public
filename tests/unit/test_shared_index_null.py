"""P7a — shared-index null generator (tasks 7a.1, 7a.1a, 7a.2, 7a.6, 7a.7).

The null seam these tests guard is NOT covered by any oracle: the `pyfixest`
fixture P7b uses consumes the null matrix and is silent about how it was built
(design D10). So the shared row index is asserted STRUCTURALLY here — directly on
the index arrays the panel emits and on the statistics they produce — mirroring
`tests/calibration/test_harness_self_validation.py::test_n6_shared_row_index_is_applied_identically_across_all_columns`.

Distributional checks alone cannot separate ONE shared resampled row index from
independent per-column draws: under an exchangeable null both recover the same
marginal law. Only the index arrays can tell them apart.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import scipy.stats as scipy_stats

from src.core.cache.algo_registry import registered_tokens
from src.simulation import hypothesis_families, multiple_testing
from src.simulation.hypothesis_families import (
    BootstrapNullGenerator,
    HypothesisFamilies,
    HypothesisFamily,
    SharedIndexNullPanel,
)
from src.simulation.multiple_testing import StrategyValidator

pytestmark = pytest.mark.fast

METHODS = ("permutation", "residual_bootstrap", "block_bootstrap")

# The variants whose null actually MOVES. `permutation` is order-invariant for a
# studentized mean, so every replicate returns the null value exactly (see
# test_permutation_null_is_degenerate_for_mean_based_families); an arm that
# compares its statistics to a scipy oracle compares ~1e-16 to ~1e-16 and cannot
# fail, which is no assertion at all.
RESAMPLING_METHODS = ("residual_bootstrap", "block_bootstrap")


def _correlated_panel(n_obs: int, n_strategies: int, rho: float, seed: int) -> np.ndarray:
    """Equicorrelated log-return panel: one common factor plus idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, 1.0, size=n_obs)
    idio = rng.normal(0.0, 1.0, size=(n_obs, n_strategies))
    values = np.sqrt(rho) * common[:, None] + np.sqrt(1.0 - rho) * idio
    return 0.01 * values + 0.0005


def _strong_mean_panel(n_obs: int, n_strategies: int, t_target: float, seed: int) -> np.ndarray:
    """A panel whose columns sit `t_target` standard errors away from zero.

    A null that is mislocated by the observed effect lands at +/- t_target, so the
    location assertions below only bite when the observed side is far from zero.
    """
    rng = np.random.default_rng(seed)
    values = 0.01 * rng.normal(0.0, 1.0, size=(n_obs, n_strategies))
    return values + t_target * 0.01 / np.sqrt(n_obs)


def _staggered_mean_panel(n_obs: int, n_strategies: int, t_step: float, seed: int) -> np.ndarray:
    """A panel whose column means climb by `t_step` standard errors per column.

    The difference families take a DIFFERENCE of two columns, so a panel whose
    columns share one mean puts every one of their hypotheses at t_obs ~ 0 and a
    mislocated null would hide inside the noise. Staggering the means is what
    gives those families an observed side far from zero.
    """
    rng = np.random.default_rng(seed)
    values = 0.01 * rng.normal(0.0, 1.0, size=(n_obs, n_strategies))
    offsets = t_step * np.arange(n_strategies) * 0.01 / np.sqrt(n_obs)
    return values + offsets[np.newaxis, :]


def _exact_constant_offset_panel(n_obs: int, offset: float, seed: int) -> np.ndarray:
    """Two columns whose difference is EXACTLY a non-zero constant.

    `x + c - x` is only exactly `c` when no rounding happens, so the values are
    dyadic multiples of 2**-16 and the offset is one too: their sum is
    representable and the subtraction is exact. Drawing plain normals instead
    would leave a ~1e-19 residual standard deviation, and the difference column
    would studentize to a huge finite number rather than the infinity a genuinely
    zero-variance column produces.
    """
    rng = np.random.default_rng(seed)
    base = rng.integers(-1000, 1000, size=n_obs) * 2.0**-16
    return np.column_stack([base, base + offset])


def _best_vs_rest_columns(matrix: np.ndarray, best_index: int) -> np.ndarray:
    """The best-vs-rest difference series for a GIVEN selection, in family order."""
    return np.column_stack([matrix[:, best_index] - matrix[:, i] for i in range(matrix.shape[1]) if i != best_index])


def _expected_block_size(n_obs: int) -> int:
    return max(1, int(2.0 * (n_obs ** (1 / 3))))


def _location_tolerance(method: str, n_obs: int, n_bootstrap: int) -> float:
    """How far a null's mean may sit from 0 before it counts as mislocated.

    Monte Carlo noise on the mean of ~n_bootstrap draws of a unit-scale statistic,
    and nothing else — the same bound for every variant.

    RESOLVED BY P7b (task 7b.10b). The moving-block scheme this bound used to make
    an allowance for drew starts uniformly on [0, n - b], so the first and last
    b-1 rows were covered by fewer blocks than interior rows and a replicate's mean
    was a RE-WEIGHTED sample mean rather than theta-hat. That displaced the null's
    mean by a mean-zero, data-dependent amount with standard deviation sqrt(2b/3n)
    in t-units (0.198 at n=200, 0.372 at the n=30 floor), and the tolerance carried
    4 of those standard deviations. `draw_shared_row_index` now wraps its blocks
    (Politis & Romano 1992), every row is covered by exactly b block positions, and
    the displacement is gone rather than tolerated — so the allowance is gone too,
    which is what makes its removal a real assertion.
    """
    return max(0.15, 5.0 / np.sqrt(n_bootstrap))


def _permutation_admissible_family(returns_matrix: np.ndarray) -> HypothesisFamily:
    """A family declaring an order-SENSITIVE statistic, which is what admits `permutation`.

    The generator rejects `permutation` for order-invariant statistics, so every
    assertion that still has to cover the permutation variant needs a family that
    opts in. What those assertions exercise is the row-index derivation, not the
    statistic, so a returns-vs-zero layout with the declared property flipped is
    the right probe: it also proves the guard reads the declared property rather
    than the family name.
    """
    return replace(HypothesisFamilies.returns_vs_zero(returns_matrix), order_invariant_statistic=False)


def _family_for(returns_matrix: np.ndarray, method: str) -> HypothesisFamily:
    """The family a variant-parametrized assertion must use for `method`."""
    if method == "permutation":
        return _permutation_admissible_family(returns_matrix)
    return HypothesisFamilies.returns_vs_zero(returns_matrix)


def _expected_row_index(root_seed: int, replicate: int, n_obs: int, method: str) -> np.ndarray:
    """Independently reproduce the documented per-replicate index derivation.

    Pure in (root_seed, replicate): a SeedSequence spawn_key, never a mutating
    ``spawn()`` on a shared sequence.
    """
    rng = np.random.default_rng(np.random.SeedSequence(entropy=root_seed, spawn_key=(replicate,)))
    if method == "permutation":
        return rng.permutation(n_obs)
    if method == "residual_bootstrap":
        return rng.integers(0, n_obs, size=n_obs)
    if method == "block_bootstrap":
        # CIRCULAR (Politis & Romano 1992): starts anywhere in [0, n), blocks wrap.
        block_size = _expected_block_size(n_obs)
        n_blocks = int(np.ceil(n_obs / block_size))
        starts = rng.integers(0, n_obs, size=n_blocks)
        return ((starts[:, None] + np.arange(block_size)[None, :]) % n_obs).ravel()[:n_obs]
    raise ValueError(f"unknown method {method!r}")


def _scipy_t_stats(matrix: np.ndarray, popmeans: np.ndarray) -> np.ndarray:
    """Per-column one-sample t against `popmeans`, via scipy (independent of production)."""
    return np.array([scipy_stats.ttest_1samp(matrix[:, s], popmeans[s]).statistic for s in range(matrix.shape[1])])


def assert_one_index_per_replicate_explains_every_column(
    source: np.ndarray, row_indices: np.ndarray, null_statistics: np.ndarray
) -> None:
    """THE null seam assertion (7a.1a).

    For every replicate, the SINGLE emitted row index must reproduce the statistic
    of EVERY column. A per-column re-draw breaks this for all columns but the one
    whose index happened to be emitted.

    The source is the RAW matrix and the null is imposed by centering each
    resampled column on the observed estimate of that column, which is the one
    convention the generator implements (see `SharedIndexNullPanel`).
    """
    n_replicates = row_indices.shape[0]
    assert n_replicates > 0, "no replicates emitted — nothing was asserted"
    observed_means = source.mean(axis=0)
    for b in range(n_replicates):
        resampled = source[row_indices[b], :]
        np.testing.assert_allclose(
            null_statistics[b, :],
            _scipy_t_stats(resampled, observed_means),
            rtol=1e-10,
            atol=1e-12,
            err_msg=(
                f"replicate {b}: the emitted row index does not explain every column — "
                "columns were resampled with independent indices, which destroys "
                "cross-strategy dependence under the null"
            ),
        )


def _legacy_per_column_indices(root_seed: int, n_obs: int, n_strategies: int, method: str) -> np.ndarray:
    """The pre-P7a defect: one FRESH index per column, within a single replicate."""
    return np.stack([_expected_row_index(root_seed + 1_000 * s, 0, n_obs, method) for s in range(n_strategies)])


def _legacy_per_column_panel(returns_matrix: np.ndarray, root_seed: int, n_bootstrap: int, method: str) -> tuple:
    """Pre-P7a statistics, emitting the first column's index as if it were shared.

    That emitted-as-shared claim is exactly what the seam assertion must refute.
    """
    n_obs, n_strategies = returns_matrix.shape
    observed_means = returns_matrix.mean(axis=0)
    emitted_indices = np.empty((n_bootstrap, n_obs), dtype=np.int64)
    stats_out = np.empty((n_bootstrap, n_strategies))
    for b in range(n_bootstrap):
        resampled = np.empty_like(returns_matrix)
        for s in range(n_strategies):
            index = _expected_row_index(root_seed + 1_000 * s, b, n_obs, method)
            if s == 0:
                emitted_indices[b, :] = index
            resampled[:, s] = returns_matrix[index, s]
        stats_out[b, :] = _scipy_t_stats(resampled, observed_means)
    return emitted_indices, stats_out


class TestSharedRowIndexIsEmitted:
    """7a.1: every variant emits one row-index vector per replicate."""

    @pytest.mark.parametrize("method", METHODS)
    def test_panel_emits_one_row_index_vector_per_replicate(self, method: str) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=6, rho=0.7, seed=101)
        family = _family_for(returns, method)
        generator = BootstrapNullGenerator(random_state=4242, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=25, method=method
        )

        assert isinstance(panel, SharedIndexNullPanel)
        assert panel.shared_row_indices.shape == (25, 120)
        assert np.issubdtype(panel.shared_row_indices.dtype, np.integer)
        assert panel.shared_row_indices.min() >= 0
        assert panel.shared_row_indices.max() <= 119
        assert panel.null_statistics.shape == (25, 6)
        assert panel.n_attempted == 25
        assert panel.method == method

    def test_permutation_indices_are_genuine_permutations(self) -> None:
        returns = _correlated_panel(n_obs=80, n_strategies=4, rho=0.5, seed=102)
        family = _permutation_admissible_family(returns)
        generator = BootstrapNullGenerator(random_state=7, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="permutation"
        )

        for b in range(10):
            np.testing.assert_array_equal(np.sort(panel.shared_row_indices[b]), np.arange(80))

    def test_residual_bootstrap_indices_sample_with_replacement(self) -> None:
        # Triangulation against the permutation case: a with-replacement draw of
        # length n over n values has repeats with probability ~1 (1 - n!/n^n).
        returns = _correlated_panel(n_obs=80, n_strategies=4, rho=0.5, seed=103)
        family = HypothesisFamilies.returns_vs_zero(returns)
        generator = BootstrapNullGenerator(random_state=7, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="residual_bootstrap"
        )

        distinct_counts = [len(np.unique(panel.shared_row_indices[b])) for b in range(10)]
        assert max(distinct_counts) < 80, "no replicate repeated a row — this is not a with-replacement draw"

    @pytest.mark.parametrize("method", METHODS)
    def test_emitted_index_matches_the_documented_pure_derivation(self, method: str) -> None:
        returns = _correlated_panel(n_obs=96, n_strategies=3, rho=0.6, seed=104)
        family = _family_for(returns, method)
        generator = BootstrapNullGenerator(random_state=555, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=8, method=method
        )

        for b in range(8):
            np.testing.assert_array_equal(
                panel.shared_row_indices[b],
                _expected_row_index(555, b, 96, method),
                err_msg=f"replicate {b} index is not a pure function of (root_seed, replicate)",
            )


class TestSharedIndexAppliedToEveryColumn:
    """7a.1a: THE null seam — the same row index reaches every column."""

    @pytest.mark.parametrize("method", RESAMPLING_METHODS)
    def test_one_index_explains_every_column(self, method: str) -> None:
        returns = _correlated_panel(n_obs=140, n_strategies=8, rho=0.85, seed=201)
        family = _family_for(returns, method)
        generator = BootstrapNullGenerator(random_state=31337, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=20, method=method
        )

        assert_one_index_per_replicate_explains_every_column(returns, panel.shared_row_indices, panel.null_statistics)

    @pytest.mark.parametrize("method", RESAMPLING_METHODS)
    def test_per_column_redraw_fails_the_seam_assertion(self, method: str) -> None:
        # The guard must be falsifiable: the pre-P7a per-column construction MUST
        # fail the very assertion the shared-index panel passes. `permutation` is
        # excluded on purpose — see
        # test_permutation_null_is_degenerate_for_mean_based_families: reordering
        # rows cannot move a mean or a standard deviation, so for that variant the
        # difference is only visible in the index arrays, asserted below.
        returns = _correlated_panel(n_obs=140, n_strategies=8, rho=0.85, seed=201)
        emitted_indices, legacy_stats = _legacy_per_column_panel(returns, root_seed=31337, n_bootstrap=5, method=method)

        with pytest.raises(AssertionError, match="does not explain every column"):
            assert_one_index_per_replicate_explains_every_column(returns, emitted_indices, legacy_stats)

    @pytest.mark.parametrize("method", METHODS)
    def test_shared_index_contract_is_not_vacuous(self, method: str) -> None:
        # The panel's contract is ONE (B, n_obs) index array. A per-column
        # generator needs S mutually different index vectors per replicate, and
        # they genuinely differ — so "one index per replicate" is a real
        # constraint on the panel, not a shape that any construction satisfies.
        per_column = _legacy_per_column_indices(root_seed=31337, n_obs=140, n_strategies=8, method=method)

        assert per_column.shape == (8, 140)
        for s in range(1, 8):
            assert not np.array_equal(per_column[0], per_column[s]), (
                f"column {s} drew the same index as column 0 — the per-column probe is not a real contrast"
            )

        returns = _correlated_panel(n_obs=140, n_strategies=8, rho=0.85, seed=201)
        family = _family_for(returns, method)
        panel = BootstrapNullGenerator(random_state=31337, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=5, method=method
        )
        assert panel.shared_row_indices.ndim == 2, (
            "the panel emitted a per-column index array — the shared-index contract is broken"
        )

    def test_permutation_null_is_degenerate_for_mean_based_families(self) -> None:
        # CHARACTERIZATION of the property the degeneracy guard exists to prevent:
        # the `permutation` variant only reorders rows, and a mean-based
        # t-statistic is invariant under reordering — so every replicate
        # reproduces the observed estimate, Eq. 5 subtracts it, and the null is a
        # point mass at exactly 0. This held for the pre-P7a per-column code too. The
        # factory family now refuses the variant outright; reaching the degenerate
        # state at all requires the order-sensitive declaration, and this is what a
        # family that declares it wrongly would get. `residual_bootstrap`, which
        # production (`multiple_testing.StrategyValidator`) uses, is NOT degenerate.
        returns = _correlated_panel(n_obs=120, n_strategies=5, rho=0.6, seed=203)
        generator = BootstrapNullGenerator(random_state=17, use_gpu=False)

        permuted = generator.generate_null_panel(
            returns_matrix=returns,
            hypothesis_family=_permutation_admissible_family(returns),
            n_bootstrap=30,
            method="permutation",
        )
        resampled = generator.generate_null_panel(
            returns_matrix=returns,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(returns),
            n_bootstrap=30,
            method="residual_bootstrap",
        )

        np.testing.assert_allclose(permuted.null_statistics, 0.0, atol=1e-9)
        assert float(np.std(resampled.null_statistics)) > 0.5, (
            "residual bootstrap produced a degenerate null too — the resampling is not moving the estimates"
        )

    def test_shared_index_preserves_cross_strategy_dependence(self) -> None:
        # Behavioural consequence of the seam: with rho=0.9 the null statistics
        # stay strongly correlated across columns. Per-column resampling would
        # drive this to ~0 and silently manufacture independence.
        returns = _correlated_panel(n_obs=250, n_strategies=6, rho=0.9, seed=202)
        family = HypothesisFamilies.returns_vs_zero(returns)
        generator = BootstrapNullGenerator(random_state=99, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=400, method="residual_bootstrap"
        )

        corr = np.corrcoef(panel.null_statistics, rowvar=False)
        off_diagonal = corr[~np.eye(6, dtype=bool)]
        assert float(np.mean(off_diagonal)) > 0.7, (
            f"null statistics decorrelated (mean off-diagonal {float(np.mean(off_diagonal)):.3f}) — "
            "the shared row index is not reaching every column"
        )


class TestGeneratorDeterminism:
    """Exact reproducibility from `random_state`, no global RNG state."""

    @pytest.mark.parametrize("method", METHODS)
    def test_same_random_state_reproduces_the_panel_bit_for_bit(self, method: str) -> None:
        returns = _correlated_panel(n_obs=100, n_strategies=5, rho=0.4, seed=301)
        family = _family_for(returns, method)

        first = BootstrapNullGenerator(random_state=2026, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=15, method=method
        )
        second = BootstrapNullGenerator(random_state=2026, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=15, method=method
        )

        np.testing.assert_array_equal(first.shared_row_indices, second.shared_row_indices)
        np.testing.assert_array_equal(first.null_statistics, second.null_statistics)

    def test_unrelated_global_numpy_draws_do_not_move_the_panel(self) -> None:
        # The generator must not read or write the legacy global np.random state.
        returns = _correlated_panel(n_obs=100, n_strategies=5, rho=0.4, seed=302)
        family = _permutation_admissible_family(returns)

        # The global state this test deliberately clobbers is process-wide: leaving
        # it reseeded would couple every later test — and, under xdist, every later
        # test on this worker — to the seeds chosen here. Restore it unconditionally.
        entry_state = np.random.get_state()
        try:
            np.random.seed(1)
            first = BootstrapNullGenerator(random_state=2026, use_gpu=False).generate_null_panel(
                returns_matrix=returns, hypothesis_family=family, n_bootstrap=12, method="permutation"
            )
            np.random.seed(99)
            np.random.normal(size=5000)
            second = BootstrapNullGenerator(random_state=2026, use_gpu=False).generate_null_panel(
                returns_matrix=returns, hypothesis_family=family, n_bootstrap=12, method="permutation"
            )
        finally:
            np.random.set_state(entry_state)

        np.testing.assert_array_equal(first.shared_row_indices, second.shared_row_indices)

    def test_different_random_state_changes_the_panel(self) -> None:
        returns = _correlated_panel(n_obs=100, n_strategies=5, rho=0.4, seed=303)
        family = _permutation_admissible_family(returns)

        first = BootstrapNullGenerator(random_state=1, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=12, method="permutation"
        )
        second = BootstrapNullGenerator(random_state=2, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=12, method="permutation"
        )

        assert not np.array_equal(first.shared_row_indices, second.shared_row_indices)


class TestEq5NullStatistics:
    """7a.6: the typed Eq-5 output P7b consumes instead of forking its own null."""

    def test_panel_carries_the_observed_estimate_scale_and_statistic(self) -> None:
        # P7b needs t_s = theta_s / sigma_s for the observed data. If the panel
        # only carried the estimate, P7b would have to recompute the scale — that
        # is exactly the fork the cross-phase contract forbids.
        returns = _correlated_panel(n_obs=200, n_strategies=5, rho=0.5, seed=401)
        family = HypothesisFamilies.returns_vs_zero(returns)
        panel = BootstrapNullGenerator(random_state=11, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="residual_bootstrap"
        )

        np.testing.assert_allclose(panel.observed_estimates, returns.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(panel.observed_scales, returns.std(axis=0, ddof=1) / np.sqrt(200), rtol=1e-12)
        np.testing.assert_allclose(panel.observed_statistics, family.test_statistics, rtol=1e-10)

    def test_studentized_statistics_are_centered_on_the_observed_estimate(self) -> None:
        returns = _correlated_panel(n_obs=200, n_strategies=5, rho=0.5, seed=402)
        family = HypothesisFamilies.returns_vs_zero(returns)
        panel = BootstrapNullGenerator(random_state=12, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=40, method="residual_bootstrap"
        )

        expected = (panel.null_estimates - panel.observed_estimates[np.newaxis, :]) / panel.null_scales
        np.testing.assert_allclose(panel.studentized_null_statistics, expected, rtol=1e-12)

    def test_the_two_statistic_fields_coincide_because_every_null_value_is_zero(self) -> None:
        # The single Eq-5 convention: the null is imposed by subtracting the
        # observed estimate, and the null distribution of a studentized statistic
        # does not depend on the hypothesised value. So for every family currently
        # supported (all of which test against 0) the raw and the Eq-5 field are
        # the SAME numbers. They are kept apart because only the second stays
        # correct once a non-zero null value is supported (P7b).
        #
        # Both are therefore checked against Eq. 5 recomputed from the panel's own
        # ingredients. Asserting the two fields against EACH OTHER would be an
        # object-identity check that no defect can fail, since one is a view of
        # the other.
        returns = _correlated_panel(n_obs=200, n_strategies=5, rho=0.5, seed=406) + 0.004
        family = HypothesisFamilies.returns_vs_zero(returns)
        panel = BootstrapNullGenerator(random_state=15, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=30, method="residual_bootstrap"
        )

        eq5 = (panel.null_estimates - panel.observed_estimates[np.newaxis, :]) / panel.null_scales
        np.testing.assert_allclose(panel.null_statistics, eq5, rtol=1e-12)
        np.testing.assert_allclose(panel.studentized_null_statistics, eq5, rtol=1e-12)
        assert panel.studentized_null_statistics is not panel.null_statistics, (
            "the two statistic fields are the SAME object — an in-place write to one silently rewrites the other"
        )

    def test_every_emitted_panel_array_is_read_only(self) -> None:
        # The panel is the P7a -> P7b contract and `frozen=True` only freezes the
        # attribute bindings, not the arrays behind them. A consumer that writes
        # into one would corrupt the panel every other consumer holds.
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=407)
        family = HypothesisFamilies.returns_vs_zero(returns)
        panel = BootstrapNullGenerator(random_state=16, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="residual_bootstrap"
        )

        array_fields = (
            "shared_row_indices",
            "null_estimates",
            "null_scales",
            "null_statistics",
            "observed_estimates",
            "observed_scales",
            "observed_statistics",
            "studentized_null_statistics",
        )
        for field_name in array_fields:
            emitted = getattr(panel, field_name)
            assert not emitted.flags.writeable, f"'{field_name}' is writeable — a consumer can mutate the panel"
            with pytest.raises(ValueError):
                emitted[...] = 0.0

    def test_a_constant_shift_moves_the_observed_side_and_leaves_the_null_alone(self) -> None:
        # Triangulation on the whole contract. Adding a constant to SOME columns
        # changes the hypothesis being asked about for those columns — their
        # observed t moves by ~4 — while the null distribution of the studentized
        # statistic is location-free and must not move at all, in any column. This
        # is what makes the panel robust to the input convention, and it is what
        # licenses injecting an effect and reusing one null panel in
        # tests/calibration/test_p7a_fwer_power.py.
        base = _correlated_panel(n_obs=200, n_strategies=5, rho=0.5, seed=403)
        shifted = base.copy()
        shifted[:, :2] += 0.004
        generator = BootstrapNullGenerator(random_state=13, use_gpu=False)

        base_panel = generator.generate_null_panel(
            returns_matrix=base,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(base),
            n_bootstrap=30,
            method="residual_bootstrap",
        )
        shifted_panel = generator.generate_null_panel(
            returns_matrix=shifted,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(shifted),
            n_bootstrap=30,
            method="residual_bootstrap",
        )

        np.testing.assert_allclose(
            shifted_panel.null_statistics,
            base_panel.null_statistics,
            rtol=1e-8,
            atol=1e-8,
            err_msg="the null distribution moved with a constant shift — it is not location-free",
        )
        observed_gap = np.abs(shifted_panel.observed_statistics - base_panel.observed_statistics)
        assert float(np.min(observed_gap[:2])) > 1.0, (
            f"the shifted columns' observed statistics barely moved (min shift {float(np.min(observed_gap[:2])):.3f}) "
            "— the observed side is not being read from the matrix that was passed in"
        )
        np.testing.assert_allclose(observed_gap[2:], 0.0, atol=1e-12)

    @pytest.mark.parametrize("method", RESAMPLING_METHODS)
    def test_vectorized_statistics_match_scipy_ttest(self, method: str) -> None:
        # The per-column scipy loop is gone; the array-wise formula must still
        # reproduce scipy exactly at critical precision.
        returns = _correlated_panel(n_obs=180, n_strategies=7, rho=0.3, seed=404)
        family = _family_for(returns, method)
        panel = BootstrapNullGenerator(random_state=14, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=12, method=method
        )

        observed_means = returns.mean(axis=0)
        for b in range(12):
            np.testing.assert_allclose(
                panel.null_statistics[b, :],
                _scipy_t_stats(returns[panel.shared_row_indices[b], :], observed_means),
                rtol=1e-12,
                atol=1e-12,
            )

    def test_panel_records_generator_provenance(self) -> None:
        returns = _correlated_panel(n_obs=100, n_strategies=3, rho=0.2, seed=405)
        family = HypothesisFamilies.returns_vs_zero(returns)
        panel = BootstrapNullGenerator(random_state=8888, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=6, method="block_bootstrap"
        )

        assert panel.generator == "shared_index_null"
        # The panel's own provenance and the registered cache token are the same
        # claim about the same generator, so they cannot be allowed to drift: a
        # panel stamped v1 served from a v2 cache is the invalidation failing
        # silently.
        registered = {token.name: token.version for token in registered_tokens()}
        assert panel.generator_version == registered["shared_index_null"]
        assert panel.root_seed == 8888
        assert panel.n_attempted == 6
        assert panel.method == "block_bootstrap"


class TestNullLocationPerVariant:
    """Where each variant's null actually SITS. This is the class whose absence let
    two mislocated nulls ship.

    The failure mode is not noise, it is a whole-distribution shift by the observed
    effect: a null built by resampling data that still carries the effect sits at
    +t_obs (nothing ever rejects), and a null that subtracts the observed estimate
    from an already-centered resample sits at -t_obs (everything rejects, and a
    step-down consumer loses all power). Both are invisible on centered data, so
    the probe carries a deliberate t_obs ~ 6.
    """

    # `residual_bootstrap` is unbiased by construction (E[theta*] = theta-hat
    # exactly), and since P7b's circular block scheme (task 7b.10b) so is
    # `block_bootstrap`: wrapping the blocks gives every row exactly b covering
    # positions, so a replicate's mean is theta-hat rather than a re-weighted
    # sample mean. Only Monte Carlo noise now separates EITHER null from 0, which
    # is why `_location_tolerance` no longer carries a per-variant allowance.

    @pytest.mark.parametrize("method", RESAMPLING_METHODS)
    def test_the_null_sits_at_zero_and_not_at_plus_or_minus_the_observed_effect(self, method: str) -> None:
        returns = _strong_mean_panel(n_obs=200, n_strategies=4, t_target=6.0, seed=701)
        family = HypothesisFamilies.returns_vs_zero(returns)
        panel = BootstrapNullGenerator(random_state=71, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=1500, method=method
        )

        assert float(np.min(np.abs(panel.observed_statistics))) > 4.0, (
            "the probe data no longer carries a strong effect — a mislocated null would pass unnoticed"
        )

        tolerance = _location_tolerance(method, n_obs=200, n_bootstrap=1500)
        for field_name in ("null_statistics", "studentized_null_statistics"):
            location = np.mean(getattr(panel, field_name), axis=0)
            assert float(np.max(np.abs(location))) < tolerance, (
                f"'{method}' {field_name} is centered at {np.round(location, 3).tolist()} instead of 0 "
                f"(observed t = {np.round(panel.observed_statistics, 2).tolist()}) — the null carries the "
                "observed effect, so the whole decision is shifted"
            )

    @pytest.mark.parametrize("method", RESAMPLING_METHODS)
    def test_the_observed_side_is_the_scipy_t_of_the_matrix_that_was_passed_in(self, method: str) -> None:
        returns = _strong_mean_panel(n_obs=200, n_strategies=4, t_target=6.0, seed=702)
        family = HypothesisFamilies.returns_vs_zero(returns)
        panel = BootstrapNullGenerator(random_state=72, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=20, method=method
        )

        np.testing.assert_allclose(
            panel.observed_statistics, _scipy_t_stats(returns, np.zeros(4)), rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(panel.observed_estimates, returns.mean(axis=0), rtol=1e-12)

    @pytest.mark.parametrize("method", RESAMPLING_METHODS)
    def test_the_null_spread_is_a_real_t_distribution(self, method: str) -> None:
        # Triangulation on the location assertion: a null crushed to a point mass
        # would also have mean ~0 and assert nothing.
        returns = _strong_mean_panel(n_obs=200, n_strategies=4, t_target=6.0, seed=703)
        panel = BootstrapNullGenerator(random_state=73, use_gpu=False).generate_null_panel(
            returns_matrix=returns,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(returns),
            n_bootstrap=1500,
            method=method,
        )

        spread = np.std(panel.studentized_null_statistics, axis=0)
        assert float(np.min(spread)) > 0.7, f"'{method}' null has collapsed (per-column sd {np.round(spread, 3)})"
        assert float(np.max(spread)) < 1.5, f"'{method}' null is over-dispersed (per-column sd {np.round(spread, 3)})"


class TestDifferenceFamilyPanels:
    """`pairwise` and `best_vs_rest` reach `generate_null_panel`, and their nulls sit at 0.

    Neither family had a single passing panel test before: every assertion that
    touched them stopped at the factory or at a guard that raised. That gap is
    what let `best_vs_rest` resample a null whose columns answered a DIFFERENT
    question in every replicate, folded around zero and located at ~+0.8 t-units,
    while the panel's own docstring claimed it was located at 0.
    """

    @pytest.mark.parametrize("method", RESAMPLING_METHODS)
    def test_the_pairwise_null_sits_at_zero_on_data_with_strong_differences(self, method: str) -> None:
        returns = _staggered_mean_panel(n_obs=200, n_strategies=4, t_step=6.0, seed=1001)
        family = HypothesisFamilies.pairwise_comparisons(returns)
        panel = BootstrapNullGenerator(random_state=1101, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=1500, method=method
        )

        assert float(np.max(np.abs(panel.observed_statistics))) > 4.0, (
            "the probe's columns no longer differ — a null carrying the observed difference would pass unnoticed"
        )
        location = np.mean(panel.null_statistics, axis=0)
        assert float(np.max(np.abs(location))) < _location_tolerance(method, n_obs=200, n_bootstrap=1500), (
            f"'{method}' pairwise null is centered at {np.round(location, 3).tolist()} instead of 0 "
            f"(observed t = {np.round(panel.observed_statistics, 2).tolist()})"
        )

    @pytest.mark.parametrize("method", RESAMPLING_METHODS)
    def test_the_best_vs_rest_null_sits_at_zero_on_data_with_strong_differences(self, method: str) -> None:
        returns = _staggered_mean_panel(n_obs=200, n_strategies=4, t_step=6.0, seed=1002)
        family = HypothesisFamilies.best_vs_rest(returns)
        panel = BootstrapNullGenerator(random_state=1102, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=1500, method=method
        )

        assert float(np.max(np.abs(panel.observed_statistics))) > 4.0, (
            "the probe's best column no longer dominates — a mislocated null would pass unnoticed"
        )
        location = np.mean(panel.null_statistics, axis=0)
        assert float(np.max(np.abs(location))) < _location_tolerance(method, n_obs=200, n_bootstrap=1500), (
            f"'{method}' best-vs-rest null is centered at {np.round(location, 3).tolist()} instead of 0 "
            f"(observed t = {np.round(panel.observed_statistics, 2).tolist()})"
        )

    def test_the_best_vs_rest_null_is_not_folded_when_the_columns_are_comparable(self) -> None:
        # THE fold probe. With comparable columns the observed argmax is decided by
        # noise, so a null that re-runs the argmax on every replicate always scores
        # whichever column won THAT replicate against the others — a maximum, not
        # the frozen contrast — and Eq. 5 then subtracts the observed estimate from
        # it. The result is |Z + t_obs| - t_obs, a folded law with a hard floor at
        # -t_obs and a mean around +0.8 t-units at t_obs ~ 0: never located at 0,
        # and under-rejecting in every direction that matters.
        returns = _correlated_panel(n_obs=200, n_strategies=5, rho=0.3, seed=1003)
        family = HypothesisFamilies.best_vs_rest(returns)
        panel = BootstrapNullGenerator(random_state=1103, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=1500, method="residual_bootstrap"
        )

        location = np.mean(panel.null_statistics, axis=0)
        assert float(np.max(np.abs(location))) < _location_tolerance("residual_bootstrap", 200, 1500), (
            f"the best-vs-rest null is centered at {np.round(location, 3).tolist()} instead of 0 — the selection "
            "is being re-run per replicate, so the null is a folded maximum rather than the frozen contrast"
        )
        floor = float(np.min(panel.null_statistics))
        assert floor < -1.0, (
            f"the null never goes below {floor:.3f} — it is bounded from below, which is the signature of a "
            "maximum that was folded around the observed estimate rather than a two-sided null"
        )

    def test_every_best_vs_rest_replicate_scores_the_selection_made_on_the_observed_data(self) -> None:
        # The selection is part of the hypothesis: "H_i: mu_best > mu_i" names ONE
        # column of the observed data. A replicate that re-selects answers a
        # different hypothesis under the same column label, so the panel's columns
        # stop being comparable across replicates.
        returns = _correlated_panel(n_obs=150, n_strategies=5, rho=0.3, seed=1004)
        family = HypothesisFamilies.best_vs_rest(returns)
        panel = BootstrapNullGenerator(random_state=1104, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=60, method="residual_bootstrap"
        )

        best_index = int(np.argmax(returns.mean(axis=0)))
        frozen_columns = _best_vs_rest_columns(returns, best_index)
        observed_means = frozen_columns.mean(axis=0)

        reselections = 0
        for b in range(60):
            resampled = returns[panel.shared_row_indices[b], :]
            if int(np.argmax(resampled.mean(axis=0))) != best_index:
                reselections += 1
            np.testing.assert_allclose(
                panel.null_statistics[b, :],
                _scipy_t_stats(_best_vs_rest_columns(resampled, best_index), observed_means),
                rtol=1e-10,
                atol=1e-12,
                err_msg=(
                    f"replicate {b} did not score the observed selection (column {best_index}) — the argmax was "
                    "recomputed on the resampled matrix, so this replicate answered a different hypothesis"
                ),
            )

        assert reselections > 0, (
            "no replicate would have re-selected a different best column, so this probe cannot tell a frozen "
            "selection from a re-run one — the probe data needs columns that are closer together"
        )

    def test_the_difference_families_observed_side_matches_their_own_test_statistics(self) -> None:
        returns = _staggered_mean_panel(n_obs=180, n_strategies=4, t_step=5.0, seed=1005)
        generator = BootstrapNullGenerator(random_state=1105, use_gpu=False)

        for family in (HypothesisFamilies.pairwise_comparisons(returns), HypothesisFamilies.best_vs_rest(returns)):
            panel = generator.generate_null_panel(
                returns_matrix=returns, hypothesis_family=family, n_bootstrap=20, method="residual_bootstrap"
            )

            np.testing.assert_allclose(
                panel.observed_statistics,
                family.test_statistics,
                rtol=1e-10,
                err_msg=f"'{family.name}' observed side is not the family's own statistic",
            )
            assert panel.null_statistics.shape == (20, len(family.test_statistics))


class TestDegenerateColumnsAreTheCallersProblemNotAnAbort:
    """A zero-variance column is a data problem, and the module says so.

    `studentize` documents that a degenerate column propagates NaN downstream and
    that the caller has to notice. The input guard must agree with that policy:
    refusing to build the panel at all turns a documented data problem into an
    error message that blames pre-centering, which is not what happened.
    """

    def test_two_strategies_differing_by_an_exact_constant_still_build_a_panel(self) -> None:
        returns = _exact_constant_offset_panel(n_obs=120, offset=2.0**-9, seed=1201)
        family = HypothesisFamilies.pairwise_comparisons(returns)

        panel = BootstrapNullGenerator(random_state=1206, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="residual_bootstrap"
        )

        assert np.isneginf(family.test_statistics[0]), (
            "the probe's difference column is no longer an exact non-zero constant"
        )
        np.testing.assert_array_equal(panel.observed_statistics, family.test_statistics)

    def test_a_constant_column_studentizes_the_way_scipy_does(self) -> None:
        # The guard compares `studentize` against the family's scipy statistics, so
        # the two have to report a degenerate scale identically: +/-inf when the
        # numerator is non-zero, NaN only for 0/0.
        constants = (2.0**-9, -(2.0**-9), 0.0)
        estimates = np.array(constants)
        scales = np.zeros(3)

        studentized = hypothesis_families.studentize(estimates, scales, np.zeros(3))

        expected = np.array([scipy_stats.ttest_1samp(np.full(120, value), 0.0).statistic for value in constants])
        np.testing.assert_array_equal(studentized, expected)
        np.testing.assert_array_equal(studentized, np.array([np.inf, -np.inf, np.nan]))


class TestSignificanceLevelsLayoutFollowsTheFamily:
    """The panel reconstructs the family's hypothesis order, it does not impose one."""

    def test_unsorted_thresholds_are_kept_in_the_order_the_caller_gave(self) -> None:
        # A list of thresholds is not required to be sorted, and the family emits
        # its hypotheses in the caller's order. A layout that sorts them pairs each
        # hypothesis with the wrong null value.
        returns = _correlated_panel(n_obs=150, n_strategies=3, rho=0.4, seed=1301)
        family = HypothesisFamilies.significance_levels(returns, significance_thresholds=[0.03, 0.01, 0.02])

        panel = BootstrapNullGenerator(random_state=1302, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=200, method="residual_bootstrap"
        )

        np.testing.assert_allclose(panel.observed_statistics, family.test_statistics, rtol=1e-10)

    def test_a_layout_that_does_not_match_the_family_says_so(self) -> None:
        # A family built from three strategies handed a two-strategy matrix yields
        # six hypotheses against nine declared ones. That is a real caller error and
        # it must be named, not surface as a numpy broadcasting failure.
        returns = _correlated_panel(n_obs=150, n_strategies=3, rho=0.4, seed=1303)
        family = HypothesisFamilies.significance_levels(returns)

        with pytest.raises(ValueError) as excinfo:
            BootstrapNullGenerator(random_state=1304, use_gpu=False).generate_null_panel(
                returns_matrix=returns[:, :2], hypothesis_family=family, n_bootstrap=10, method="residual_bootstrap"
            )

        message = str(excinfo.value)
        assert "broadcast" not in message, f"the mismatch surfaced as a numpy shape error: {message}"
        assert "9" in message and "6" in message, f"the error does not report both hypothesis counts: {message}"


class TestTheGeneratorOwnsTheCentering:
    """One input convention: the RAW matrix the family was built from.

    The generator imposes the null itself. A caller that centers first destroys the
    observed means the Eq-5 comparison needs, and nothing downstream can recover
    them — so the panel refuses the input instead of returning a truthful-looking
    panel whose observed side is 0.
    """

    def test_a_pre_centered_matrix_is_refused(self) -> None:
        returns = _correlated_panel(n_obs=150, n_strategies=4, rho=0.5, seed=801) + 0.004
        family = HypothesisFamilies.returns_vs_zero(returns)
        generator = BootstrapNullGenerator(random_state=81, use_gpu=False)

        with pytest.raises(ValueError) as excinfo:
            generator.generate_null_panel(
                returns_matrix=returns - returns.mean(axis=0)[np.newaxis, :],
                hypothesis_family=family,
                n_bootstrap=10,
                method="residual_bootstrap",
            )

        message = str(excinfo.value)
        assert "test_statistics" in message, f"the error does not name the disagreement it found: {message}"
        assert "raw" in message.lower(), f"the error does not state the required input convention: {message}"

    def test_the_raw_matrix_the_family_was_built_from_is_accepted(self) -> None:
        # The guard must not be a blanket refusal: the documented convention works.
        returns = _correlated_panel(n_obs=150, n_strategies=4, rho=0.5, seed=802) + 0.004
        family = HypothesisFamilies.returns_vs_zero(returns)

        panel = BootstrapNullGenerator(random_state=82, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="residual_bootstrap"
        )

        np.testing.assert_allclose(panel.observed_statistics, family.test_statistics, rtol=1e-10)

    def test_a_non_zero_null_mean_is_derived_rather_than_refused(self) -> None:
        # SUPERSEDED BY P7b (task 7b: manifest extension). This used to assert the
        # opposite - that a non-zero `null_mean` was REFUSED - because the panel
        # re-derived every hypothesis's null value from the family NAME and
        # hardcoded 0 for returns-vs-zero, so a family built against 0.002
        # disagreed with its own panel and the input guard fired. The family now
        # carries `null_values` as data, so the value is read rather than guessed
        # and the panel reproduces the family's statistics exactly.
        returns = _correlated_panel(n_obs=150, n_strategies=4, rho=0.5, seed=803)
        family = HypothesisFamilies.returns_vs_zero(returns, null_mean=0.002)
        generator = BootstrapNullGenerator(random_state=83, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=400, method="residual_bootstrap"
        )

        np.testing.assert_allclose(panel.observed_statistics, family.test_statistics, rtol=1e-10)
        # The null is location-free: Eq. 5 centers on theta-hat, never on the
        # hypothesised value, so moving the null value moves ONLY the observed side.
        at_zero = generator.generate_null_panel(
            returns_matrix=returns,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(returns, null_mean=0.0),
            n_bootstrap=400,
            method="residual_bootstrap",
        )
        np.testing.assert_array_equal(panel.studentized_null_statistics, at_zero.studentized_null_statistics)
        assert np.all(panel.observed_statistics < at_zero.observed_statistics)

    def test_the_significance_levels_family_keeps_its_thresholds(self) -> None:
        # Triangulation on the guard: a family whose null values are genuinely
        # non-zero is NOT refused, because the panel reconstructs its layout
        # exactly. Its null is location-free like every other family's, so the
        # thresholds only ever enter the observed side.
        returns = _correlated_panel(n_obs=150, n_strategies=3, rho=0.4, seed=804)
        family = HypothesisFamilies.significance_levels(returns)

        panel = BootstrapNullGenerator(random_state=84, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=400, method="residual_bootstrap"
        )

        np.testing.assert_allclose(panel.observed_statistics, family.test_statistics, rtol=1e-10)
        assert float(np.max(np.abs(np.mean(panel.studentized_null_statistics, axis=0)))) < 0.15, (
            "the significance-levels null is not located at 0 — it still carries the thresholds"
        )


class TestProductionPanelContract:
    """`StrategyValidator.last_null_panel` — the panel P7b will consume.

    Asserted through the production entry point, because the defect this covers
    lived in the CALL, not in the generator: the validator used to center the
    matrix before handing it over, which zeroed the panel's whole observed side.
    """

    def test_the_validator_panel_carries_the_real_observed_side(self) -> None:
        returns = _strong_mean_panel(n_obs=200, n_strategies=5, t_target=5.0, seed=901)
        validator = StrategyValidator(alpha=0.05, method="fdr_bh", n_bootstrap=200, use_gpu=False, random_state=9)

        validator.validate_strategy_returns(returns_matrix=returns)
        panel = validator.last_null_panel

        np.testing.assert_allclose(panel.observed_estimates, returns.mean(axis=0), rtol=1e-12)
        np.testing.assert_allclose(panel.observed_statistics, _scipy_t_stats(returns, np.zeros(5)), rtol=1e-10)
        assert float(np.min(np.abs(panel.observed_statistics))) > 3.0, (
            "the panel's observed statistics collapsed toward 0 — the validator centered the matrix "
            "before handing it to the generator and destroyed the observed side"
        )

    def test_the_validator_panel_null_is_still_located_at_zero(self) -> None:
        returns = _strong_mean_panel(n_obs=200, n_strategies=5, t_target=5.0, seed=902)
        validator = StrategyValidator(alpha=0.05, method="fdr_bh", n_bootstrap=1000, use_gpu=False, random_state=9)

        validator.validate_strategy_returns(returns_matrix=returns)
        location = np.mean(validator.last_null_panel.studentized_null_statistics, axis=0)

        assert float(np.max(np.abs(location))) < 0.15, (
            f"the production null is centered at {np.round(location, 3).tolist()} instead of 0"
        )

    def test_the_validator_accepts_a_non_zero_null_mean(self) -> None:
        # SUPERSEDED BY P7b: this asserted a refusal. See
        # TestTheGeneratorOwnsTheCentering::test_a_non_zero_null_mean_is_derived_rather_than_refused.
        returns = _correlated_panel(n_obs=150, n_strategies=4, rho=0.5, seed=903)
        validator = StrategyValidator(alpha=0.05, method="fdr_bh", n_bootstrap=50, use_gpu=False, random_state=9)

        validator.validate_strategy_returns(returns_matrix=returns, null_mean=0.002)

        panel = validator.last_null_panel
        assert panel is not None
        expected = (returns.mean(axis=0) - 0.002) / (returns.std(axis=0, ddof=1) / np.sqrt(returns.shape[0]))
        np.testing.assert_allclose(panel.observed_statistics, expected, rtol=1e-10)


class TestOneCodePathForEveryProblemSize:
    """7a.2 / D6 / registry item 15.1: the `n_strategies * n_bootstrap > 5000`
    branch is gone, so the same analysis cannot change meaning with the number of
    strategies."""

    def test_first_columns_are_identical_below_and_above_the_former_threshold(self) -> None:
        # 4 strategies x 20 replicates = 80 (old: shared-index generator);
        # 400 strategies x 20 replicates = 8000 (old: parallel per-column engine).
        # The row index is a function of (root_seed, replicate, n_obs) alone, so
        # the SAME four strategies must get the SAME null either way.
        wide = _correlated_panel(n_obs=100, n_strategies=400, rho=0.5, seed=501)
        narrow = wide[:, :4]
        generator = BootstrapNullGenerator(random_state=606, use_gpu=False)

        wide_panel = generator.generate_null_panel(
            returns_matrix=wide,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(wide),
            n_bootstrap=20,
            method="residual_bootstrap",
        )
        narrow_panel = generator.generate_null_panel(
            returns_matrix=narrow,
            hypothesis_family=HypothesisFamilies.returns_vs_zero(narrow),
            n_bootstrap=20,
            method="residual_bootstrap",
        )

        np.testing.assert_array_equal(wide_panel.shared_row_indices, narrow_panel.shared_row_indices)
        np.testing.assert_allclose(
            wide_panel.null_statistics[:, :4],
            narrow_panel.null_statistics,
            rtol=1e-12,
            atol=1e-12,
            err_msg="the same four strategies got a different null once the problem crossed 5000 elements",
        )

    def test_chunk_size_does_not_change_the_panel(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Chunking is a memory strategy, never a statistical one: forcing one
        # replicate per chunk must reproduce the default chunking bit for bit.
        returns = _correlated_panel(n_obs=90, n_strategies=6, rho=0.4, seed=502)
        family = HypothesisFamilies.returns_vs_zero(returns)
        default_panel = BootstrapNullGenerator(random_state=77, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=32, method="residual_bootstrap"
        )

        monkeypatch.setattr(hypothesis_families, "NULL_PANEL_WORKING_SET_BYTES", 1)
        assert hypothesis_families.null_panel_chunk_size(90, 6, 32) == 1
        single_replicate_panel = BootstrapNullGenerator(random_state=77, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=32, method="residual_bootstrap"
        )

        np.testing.assert_array_equal(default_panel.shared_row_indices, single_replicate_panel.shared_row_indices)
        np.testing.assert_array_equal(default_panel.null_statistics, single_replicate_panel.null_statistics)

    def test_chunk_size_is_derived_from_the_memory_budget(self) -> None:
        # Triangulation on the derivation itself: a bigger per-replicate working
        # set must buy fewer replicates per chunk, and the budget always yields at
        # least one.
        budget = hypothesis_families.NULL_PANEL_WORKING_SET_BYTES
        small = hypothesis_families.null_panel_chunk_size(n_obs=100, n_columns=10, n_bootstrap=10_000)
        large = hypothesis_families.null_panel_chunk_size(n_obs=5_000, n_columns=400, n_bootstrap=10_000)

        assert small == min(10_000, budget // (100 * 10 * 8))
        assert large < small
        assert hypothesis_families.null_panel_chunk_size(n_obs=10**6, n_columns=10**4, n_bootstrap=10) == 1

    def test_validator_never_routes_through_the_parallel_bootstrap_engine(self) -> None:
        # 120 strategies x 50 replicates = 6000 > 5000: the size that used to
        # silently switch to per-column resampling.
        #
        # P7b DELETED `ParallelBootstrapEngine.parallel_bootstrap_resampling`
        # outright, so there is no longer a method to monkeypatch into a tripwire.
        # Its absence is the stronger statement — the dual path cannot be reached
        # by any route, not merely by this one — and is asserted directly.
        from src.simulation.advanced_optimization import ParallelBootstrapEngine

        assert not hasattr(ParallelBootstrapEngine, "parallel_bootstrap_resampling")

        returns = _correlated_panel(n_obs=60, n_strategies=120, rho=0.5, seed=503)
        validator = StrategyValidator(alpha=0.05, method="fdr_bh", n_bootstrap=50, use_gpu=False, random_state=5)

        result = validator.validate_strategy_returns(returns_matrix=returns)

        assert len(result.significant_strategies) + len(result.insignificant_strategies) == 120
        assert "device_used" not in result.summary_statistics, (
            "a parallel-engine performance metric leaked into the summary — the dual path still ran"
        )

    def test_dual_path_branch_is_absent_from_the_source(self) -> None:
        # 7a.8 gate evidence: the branch is gone from the file, not merely unused.
        # Comments are stripped so the documentation OF the removal cannot satisfy
        # or break the check — only executable code is inspected.
        source = Path(multiple_testing.__file__).read_text(encoding="utf-8")
        code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("#"))

        assert "parallel_bootstrap_resampling" not in code, (
            "multiple_testing.py still calls the per-column parallel resampler"
        )
        assert "> 5000" not in code, "multiple_testing.py still branches on the 5000-element threshold"
        assert "generate_null_panel" in code, "multiple_testing.py does not consume the shared-index panel"


class TestDefaultNullMethod:
    """The API default is `residual_bootstrap`, never the degenerate `permutation`."""

    def test_generate_null_panel_defaults_to_residual_bootstrap(self) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=601)
        family = HypothesisFamilies.returns_vs_zero(returns)
        generator = BootstrapNullGenerator(random_state=4242, use_gpu=False)

        defaulted = generator.generate_null_panel(returns_matrix=returns, hypothesis_family=family, n_bootstrap=30)
        explicit = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=30, method="residual_bootstrap"
        )

        assert defaulted.method == "residual_bootstrap"
        np.testing.assert_array_equal(defaulted.null_statistics, explicit.null_statistics)
        assert float(np.std(defaulted.null_statistics)) > 0.5, (
            "the defaulted null is a point mass — an unqualified call must never produce a null that rejects nothing"
        )

    def test_generate_null_distribution_defaults_to_residual_bootstrap(self) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=602)
        family = HypothesisFamilies.returns_vs_zero(returns)
        generator = BootstrapNullGenerator(random_state=4242, use_gpu=False)

        defaulted = generator.generate_null_distribution(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=30
        )
        explicit = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=30, method="residual_bootstrap"
        ).null_statistics

        np.testing.assert_array_equal(defaulted, explicit)
        assert float(np.std(defaulted)) > 0.5, "the defaulted raw null distribution is a point mass"


class TestPermutationDegeneracyGuard:
    """`permutation` is refused for order-invariant statistics, and only for those.

    Reordering a column's rows cannot move a mean or a ddof=1 standard deviation, so
    a studentized-mean family reproduces its observed estimate on every replicate
    and Eq. 5 sends it to exactly 0: a point mass that rejects nothing at any alpha. The
    variant is refused rather than silently repaired because the caller asked for a
    specific resampling scheme.
    """

    def test_every_factory_family_declares_an_order_invariant_statistic(self) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=603)
        families = (
            HypothesisFamilies.returns_vs_zero(returns),
            HypothesisFamilies.pairwise_comparisons(returns),
            HypothesisFamilies.best_vs_rest(returns),
            HypothesisFamilies.significance_levels(returns),
        )

        for family in families:
            assert family.order_invariant_statistic is True, (
                f"'{family.name}' studentizes a mean, which no row reordering can move"
            )

    def test_generate_null_panel_refuses_permutation_for_an_order_invariant_family(self) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=604)
        family = HypothesisFamilies.returns_vs_zero(returns)
        generator = BootstrapNullGenerator(random_state=17, use_gpu=False)

        with pytest.raises(ValueError) as excinfo:
            generator.generate_null_panel(
                returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="permutation"
            )

        message = str(excinfo.value)
        assert "order-invariant" in message, f"the error does not name the family property that caused it: {message}"
        assert "point mass" in message, f"the error does not state the degeneracy rationale: {message}"
        assert "residual_bootstrap" in message, f"the error does not point at an admissible variant: {message}"

    def test_generate_null_distribution_refuses_permutation_for_an_order_invariant_family(self) -> None:
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=605)
        family = HypothesisFamilies.best_vs_rest(returns)
        generator = BootstrapNullGenerator(random_state=17, use_gpu=False)

        with pytest.raises(ValueError, match="point mass"):
            generator.generate_null_distribution(
                returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="permutation"
            )

    def test_permutation_stays_available_for_an_order_sensitive_family(self) -> None:
        # The guard is family-driven, not a blanket removal of the variant.
        returns = _correlated_panel(n_obs=80, n_strategies=4, rho=0.5, seed=606)
        family = _permutation_admissible_family(returns)
        generator = BootstrapNullGenerator(random_state=17, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=10, method="permutation"
        )

        assert panel.method == "permutation"
        for b in range(10):
            np.testing.assert_array_equal(np.sort(panel.shared_row_indices[b]), np.arange(80))

    @pytest.mark.parametrize("method", ("residual_bootstrap", "block_bootstrap"))
    def test_the_guard_refuses_no_variant_other_than_permutation(self, method: str) -> None:
        # Triangulation on the method axis: an order-invariant family keeps both
        # resampling variants, because with-replacement draws DO move a mean.
        returns = _correlated_panel(n_obs=120, n_strategies=4, rho=0.5, seed=607)
        family = HypothesisFamilies.returns_vs_zero(returns)
        generator = BootstrapNullGenerator(random_state=17, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=30, method=method
        )

        assert panel.method == method
        assert float(np.std(panel.null_statistics)) > 0.5, f"'{method}' produced a degenerate null for {family.name}"


class TestAlgoTokenRegistration:
    """7a.7: the P7a cache token is registered at import time (EC4/D3)."""

    def test_shared_index_null_token_is_registered(self) -> None:
        tokens = {token.name: token.version for token in registered_tokens()}

        assert tokens.get("shared_index_null") == "v2", (
            "src/simulation must register ('shared_index_null', 'v2') at import time (task 7a.7) — the "
            "circular block scheme (7b.10b) changed the emitted index stream for identical inputs, so a "
            "cache entry written before it must not be served after it (D3/EC4). Registered tokens: "
            f"{sorted(tokens)}"
        )
