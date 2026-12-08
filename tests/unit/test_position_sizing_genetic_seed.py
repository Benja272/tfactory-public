"""Reproducibility of the genetic path of find_optimal_f under an explicit seed."""

import numpy as np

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
