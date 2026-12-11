"""Reproducibility of the genetic path of find_optimal_f under an explicit seed."""

import numpy as np

from src.core import position_sizing
from src.core.position_sizing import GeneticConfig, find_optimal_f


def _profitable_matrix() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.normal(0.004, 0.018, (50, 4))


def _run(seed: int):
    config = GeneticConfig.for_testing()
    config.random_seed = seed
    return find_optimal_f(
        _profitable_matrix(),
        n_clusters=3,
        max_dd_threshold=0.3,
        optimization_method="genetic",
        genetic_config=config,
    )


class TestGeneticSeedReproducibility:
    def test_same_seed_gives_identical_optimal_f_and_clusters(self):
        first = _run(123)
        for _ in range(2):
            again = _run(123)
            np.testing.assert_array_equal(first.optimal_f_vector, again.optimal_f_vector)
            for d1, d2 in zip(first.empirical_distributions, again.empirical_distributions):
                np.testing.assert_array_equal(d1.labels, d2.labels)

    def test_default_seed_is_none(self):
        assert GeneticConfig().random_seed is None
        assert GeneticConfig.for_testing().random_seed is None

    def test_constructor_accepts_seed(self):
        assert GeneticConfig(random_seed=7).random_seed == 7


class _RawSolutionRecorder:
    """Wraps the genetic optimizer and keeps the raw (pre-normalization) f vector."""

    def __init__(self, original):
        self.original = original
        self.raw = None

    def __call__(self, *args, **kwargs):
        solution, success = self.original(*args, **kwargs)
        self.raw = np.array(solution)
        return solution, success


class TestFBoundsBoundSearchOnly:
    def test_sum_above_one_is_divided_by_sum(self, monkeypatch):
        recorder = _RawSolutionRecorder(position_sizing._optimize_f_genetic)
        monkeypatch.setattr(position_sizing, "_optimize_f_genetic", recorder)

        # Seed 1: the feasible-side constraint (risk <= max_dd_threshold) leaves seed 0 off the bound.
        result = _run(1)
        raw = recorder.raw
        final = np.asarray(result.optimal_f_vector)

        assert raw.sum() > 1.0, "seed 1 must exercise the normalization branch"
        assert abs(final.sum() - 1.0) < 1e-12
        assert np.all(final > 0) and np.all(final <= 1.0)
        np.testing.assert_allclose(final, raw / raw.sum(), rtol=0, atol=1e-12)
        floor_idx = int(np.argmin(raw))
        assert raw[floor_idx] == 0.01
        assert final[floor_idx] < 0.01
        assert abs(final[floor_idx] - 0.01 / raw.sum()) < 1e-12
