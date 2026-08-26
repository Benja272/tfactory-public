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


def _correlated_panel(n_obs: int, n_strategies: int, rho: float, seed: int) -> np.ndarray:
    """Equicorrelated log-return panel: one common factor plus idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0.0, 1.0, size=n_obs)
    idio = rng.normal(0.0, 1.0, size=(n_obs, n_strategies))
    values = np.sqrt(rho) * common[:, None] + np.sqrt(1.0 - rho) * idio
    return 0.01 * values + 0.0005


def _expected_block_size(n_obs: int) -> int:
    return max(1, int(2.0 * (n_obs ** (1 / 3))))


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
        block_size = _expected_block_size(n_obs)
        n_blocks = int(np.ceil(n_obs / block_size))
        starts = rng.integers(0, n_obs - block_size + 1, size=n_blocks)
        return (starts[:, None] + np.arange(block_size)[None, :]).ravel()[:n_obs]
    raise ValueError(f"unknown method {method!r}")


def _expected_source_matrix(returns_matrix: np.ndarray, method: str) -> np.ndarray:
    """The matrix each variant resamples FROM (centering is per-variant, unchanged)."""
    means = np.mean(returns_matrix, axis=0)
    if method == "permutation":
        return returns_matrix - means[np.newaxis, :]
    if method == "residual_bootstrap":
        if np.allclose(means, 0, atol=1e-10):
            return returns_matrix
        return returns_matrix - means[np.newaxis, :]
    if method == "block_bootstrap":
        return returns_matrix
    raise ValueError(f"unknown method {method!r}")


def _scipy_t_stats(matrix: np.ndarray) -> np.ndarray:
    """Per-column one-sample t against zero, via scipy (independent of production)."""
    return np.array([scipy_stats.ttest_1samp(matrix[:, s], 0.0).statistic for s in range(matrix.shape[1])])


def assert_one_index_per_replicate_explains_every_column(
    source: np.ndarray, row_indices: np.ndarray, null_statistics: np.ndarray
) -> None:
    """THE null seam assertion (7a.1a).

    For every replicate, the SINGLE emitted row index must reproduce the statistic
    of EVERY column. A per-column re-draw breaks this for all columns but the one
    whose index happened to be emitted.
    """
    n_replicates = row_indices.shape[0]
    assert n_replicates > 0, "no replicates emitted — nothing was asserted"
    for b in range(n_replicates):
        resampled = source[row_indices[b], :]
        np.testing.assert_allclose(
            null_statistics[b, :],
            _scipy_t_stats(resampled),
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
    source = _expected_source_matrix(returns_matrix, method)
    emitted_indices = np.empty((n_bootstrap, n_obs), dtype=np.int64)
    stats_out = np.empty((n_bootstrap, n_strategies))
    for b in range(n_bootstrap):
        resampled = np.empty_like(source)
        for s in range(n_strategies):
            index = _expected_row_index(root_seed + 1_000 * s, b, n_obs, method)
            if s == 0:
                emitted_indices[b, :] = index
            resampled[:, s] = source[index, s]
        stats_out[b, :] = _scipy_t_stats(resampled)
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

    @pytest.mark.parametrize("method", METHODS)
    def test_one_index_explains_every_column(self, method: str) -> None:
        returns = _correlated_panel(n_obs=140, n_strategies=8, rho=0.85, seed=201)
        family = _family_for(returns, method)
        generator = BootstrapNullGenerator(random_state=31337, use_gpu=False)

        panel = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=20, method=method
        )

        assert_one_index_per_replicate_explains_every_column(
            _expected_source_matrix(returns, method), panel.shared_row_indices, panel.null_statistics
        )

    @pytest.mark.parametrize("method", ("residual_bootstrap", "block_bootstrap"))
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
            assert_one_index_per_replicate_explains_every_column(
                _expected_source_matrix(returns, method), emitted_indices, legacy_stats
            )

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
        # the `permutation` variant centers each column and then reorders rows, and
        # a mean-based t-statistic is invariant under reordering — so every
        # replicate returns exactly 0 and the null is a point mass. This held for
        # the pre-P7a per-column code too (it centered per column as well). The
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

        np.random.seed(1)
        first = BootstrapNullGenerator(random_state=2026, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=12, method="permutation"
        )
        np.random.seed(99)
        np.random.normal(size=5000)
        second = BootstrapNullGenerator(random_state=2026, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=12, method="permutation"
        )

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

    def test_uncentered_input_makes_eq5_differ_from_the_raw_statistic(self) -> None:
        # Triangulation: with a real mean in the data the Eq-5 centering shifts the
        # whole null, which is the entire point of Eq-5. With already-centered data
        # (what StrategyValidator passes) the two coincide.
        returns = _correlated_panel(n_obs=200, n_strategies=5, rho=0.5, seed=403) + 0.004
        family = HypothesisFamilies.returns_vs_zero(returns)
        generator = BootstrapNullGenerator(random_state=13, use_gpu=False)

        uncentered = generator.generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=30, method="residual_bootstrap"
        )
        centered = generator.generate_null_panel(
            returns_matrix=returns - returns.mean(axis=0)[np.newaxis, :],
            hypothesis_family=family,
            n_bootstrap=30,
            method="residual_bootstrap",
        )

        raw_gap = np.abs(uncentered.studentized_null_statistics - uncentered.null_statistics)
        assert float(np.mean(raw_gap)) > 1.0, (
            f"Eq-5 centering barely moved the statistic (mean shift {float(np.mean(raw_gap)):.3f}) — "
            "the null is not being centered on the original estimate"
        )
        np.testing.assert_allclose(
            centered.studentized_null_statistics, centered.null_statistics, rtol=1e-10, atol=1e-12
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_vectorized_statistics_match_scipy_ttest(self, method: str) -> None:
        # The per-column scipy loop is gone; the array-wise formula must still
        # reproduce scipy exactly at critical precision.
        returns = _correlated_panel(n_obs=180, n_strategies=7, rho=0.3, seed=404)
        family = _family_for(returns, method)
        panel = BootstrapNullGenerator(random_state=14, use_gpu=False).generate_null_panel(
            returns_matrix=returns, hypothesis_family=family, n_bootstrap=12, method=method
        )

        source = _expected_source_matrix(returns, method)
        for b in range(12):
            np.testing.assert_allclose(
                panel.null_statistics[b, :],
                _scipy_t_stats(source[panel.shared_row_indices[b], :]),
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
        assert panel.generator_version == "v1"
        assert panel.root_seed == 8888
        assert panel.n_attempted == 6
        assert panel.method == "block_bootstrap"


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

    def test_validator_never_routes_through_the_parallel_bootstrap_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 120 strategies x 50 replicates = 6000 > 5000: the size that used to
        # silently switch to per-column resampling.
        returns = _correlated_panel(n_obs=60, n_strategies=120, rho=0.5, seed=503)
        validator = StrategyValidator(alpha=0.05, method="fdr_bh", n_bootstrap=50, use_gpu=False, random_state=5)

        def _forbidden(*args: object, **kwargs: object) -> None:
            raise AssertionError(
                "validate_strategy_returns routed a large problem through "
                "ParallelBootstrapEngine.parallel_bootstrap_resampling — that is the per-column dual path"
            )

        monkeypatch.setattr(validator.parallel_engine, "parallel_bootstrap_resampling", _forbidden)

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

    Centering a column and then reordering its rows cannot move a mean or a ddof=1
    standard deviation, so a studentized-mean family gets exactly its null value on
    every replicate: a point mass at 0 that rejects nothing at any alpha. The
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

        assert tokens.get("shared_index_null") == "v1", (
            "src/simulation must register ('shared_index_null', 'v1') at import time (task 7a.7) — "
            f"registered tokens: {sorted(tokens)}"
        )
