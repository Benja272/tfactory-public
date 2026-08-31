"""Tests for optional cupy dependency — GPU fallback when cupy is absent.

GPU support lives behind a single source of truth: ``src.simulation.gpu_backend``.
That module performs the one and only ``import cupy``. To simulate a GPU-less
environment (CI, CPU-only boxes) these tests mask cupy in ``sys.modules`` and reload
``gpu_backend`` followed by every engine module so they re-bind ``cp = None`` /
``CUPY_AVAILABLE = False``. A teardown reloads everything WITHOUT the mask so the rest
of the suite sees the real backend again.
"""

import importlib
import sys

import numpy as np
import pytest

# Reload order respects inter-module dependencies (monte_carlo imports from bootstrap).
_MISSING = object()
_BACKEND = "src.simulation.gpu_backend"
_ENGINES = [
    "src.simulation.bootstrap_engine",
    "src.simulation.monte_carlo_engine",
    "src.simulation.advanced_optimization",
    "src.simulation.hypothesis_families",
]
# Reload backend first so engines re-bind cp / CUPY_AVAILABLE from it.
_RELOAD_ORDER = [_BACKEND, *_ENGINES]


def _reload(full_name: str):
    """Force a fresh import of *full_name* respecting the current sys.modules mask."""
    if full_name in sys.modules:
        del sys.modules[full_name]
    return importlib.import_module(full_name)


@pytest.fixture
def cupy_absent():
    """Reload the GPU backend and all engines as if cupy were not installed.

    Manages ``sys.modules['cupy']`` directly (NOT via monkeypatch) so the restore
    order is guaranteed: real cupy is reinstated FIRST, then every module is reloaded
    against it. Doing this in a monkeypatch teardown would reload while cupy is still
    masked (monkeypatch finalizes after this fixture), permanently caching cp=None.

    Yields a resolver ``get(name)`` returning the reloaded (masked) module.
    """
    real_cupy = sys.modules.get("cupy", _MISSING)
    sys.modules["cupy"] = None  # makes `import cupy` raise ImportError
    try:
        reloaded = {name: _reload(name) for name in _RELOAD_ORDER}
        yield lambda name: reloaded[name]
    finally:
        if real_cupy is _MISSING:
            sys.modules.pop("cupy", None)
        else:
            sys.modules["cupy"] = real_cupy
        for name in _RELOAD_ORDER:
            _reload(name)


@pytest.mark.fast
class TestGpuBackend:
    def test_backend_imports_without_cupy(self, cupy_absent) -> None:
        backend = cupy_absent(_BACKEND)
        assert backend.CUPY_AVAILABLE is False
        assert backend.cp is None
        assert backend.gpu_device_available() is False
        # ArrayLike must collapse to plain np.ndarray when cupy is unavailable.
        assert backend.ArrayLike is np.ndarray


@pytest.mark.fast
class TestBootstrapEngineNoCupy:
    def test_engine_degrades_to_cpu(self, cupy_absent) -> None:
        mod = cupy_absent("src.simulation.bootstrap_engine")
        engine = mod.BootstrapEngine(use_gpu=True)
        assert engine.gpu_available is False
        assert engine.use_gpu is False

    def test_cpu_computation_returns_finite_result(self, cupy_absent) -> None:
        mod = cupy_absent("src.simulation.bootstrap_engine")
        rng = np.random.default_rng(42)
        data = rng.normal(0.001, 0.01, 50)
        engine = mod.BootstrapEngine(use_gpu=True, random_state=42)
        samples = engine.resample(data, n_bootstrap=20, method="simple")
        assert samples.shape == (20, 50)
        assert np.all(np.isfinite(samples))


@pytest.mark.fast
class TestMonteCarloEngineNoCupy:
    def test_engine_degrades_to_cpu(self, cupy_absent) -> None:
        mod = cupy_absent("src.simulation.monte_carlo_engine")
        engine = mod.MonteCarloEngine(use_gpu=True)
        assert engine.gpu_available is False
        assert engine.use_gpu is False

    def test_cpu_computation_returns_finite_result(self, cupy_absent) -> None:
        """MonteCarloEngine.generate_permutation_batch with a tiny synthetic dataset."""
        mod = cupy_absent("src.simulation.monte_carlo_engine")

        import pandas as pd

        from src.preprocessing import OHLCData

        rng = np.random.default_rng(42)
        n = 60
        dates = pd.date_range("2024-01-01", periods=n, freq="D")
        prices = np.cumprod(1 + rng.normal(0.0005, 0.01, n)) * 100
        df = pd.DataFrame(
            {
                "Open": prices * (1 + rng.normal(0, 0.001, n)),
                "High": prices * (1 + np.abs(rng.normal(0, 0.002, n))),
                "Low": prices * (1 - np.abs(rng.normal(0, 0.002, n))),
                "Close": prices,
                "Volume": rng.integers(1000, 5000, n),
            },
            index=dates,
        )
        ohlc = OHLCData(data=df, symbol="TEST", timeframe="1d", is_log_space=False)

        engine = mod.MonteCarloEngine(use_gpu=True, random_state=42)
        batches = engine.generate_permutation_batch(ohlc, n_permutations=3)
        assert len(batches) == 3
        for b in batches:
            assert isinstance(b, OHLCData)


@pytest.mark.fast
class TestAdvancedOptimizationNoCupy:
    def test_parallel_engine_degrades_to_cpu(self, cupy_absent) -> None:
        mod = cupy_absent("src.simulation.advanced_optimization")
        config = mod.OptimizationConfig(use_gpu=True)
        engine = mod.ParallelBootstrapEngine(config)
        # When cupy is absent, GPUAcceleration must not be instantiated.
        assert engine.gpu_engine is None

    def test_cpu_null_panel_returns_finite_result(self, cupy_absent) -> None:
        # Was `parallel_bootstrap_resampling`, deleted in P7b (per-column dual
        # path). The CPU-degradation property it covered now belongs to the
        # shared-index generator, which is the only null builder left.
        mod = cupy_absent("src.simulation.hypothesis_families")
        rng = np.random.default_rng(42)
        data = rng.normal(0.001, 0.01, (30, 3))
        generator = mod.BootstrapNullGenerator(use_gpu=True, random_state=42)
        assert generator.use_gpu is False
        panel = generator.generate_null_panel(
            returns_matrix=data,
            hypothesis_family=mod.HypothesisFamilies.returns_vs_zero(data),
            n_bootstrap=10,
        )
        assert panel.null_statistics.shape == (10, 3)
        assert np.all(np.isfinite(panel.null_statistics))


@pytest.mark.fast
class TestHypothesisFamiliesNoCupy:
    def test_null_generator_degrades_to_cpu(self, cupy_absent) -> None:
        mod = cupy_absent("src.simulation.hypothesis_families")
        gen = mod.BootstrapNullGenerator(use_gpu=True, random_state=42)
        assert gen.use_gpu is False

    def test_cpu_null_distribution_returns_finite_result(self, cupy_absent) -> None:
        mod = cupy_absent("src.simulation.hypothesis_families")
        rng = np.random.default_rng(42)
        data = rng.normal(0.001, 0.01, (40, 2))
        family = mod.HypothesisFamilies.returns_vs_zero(data)
        gen = mod.BootstrapNullGenerator(use_gpu=True, random_state=42)
        null_dist = gen.generate_null_distribution(data, family, n_bootstrap=15)
        assert null_dist.shape[0] == 15
        assert np.all(np.isfinite(null_dist))
